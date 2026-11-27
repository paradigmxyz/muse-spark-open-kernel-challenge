# okc: problem=muse_bf16_proj

# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
# following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
# disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
# following disclaimer in the documentation and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
# products derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
# INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
# (The persistent GEMMs and their TMA / pipeline setup derive from NVIDIA's CUTLASS CuTe DSL Hopper examples.)

# The cgemv (qkv_gate / o / pooler / unpooler m 1), sk2 (o / unpooler m 16) and rgemv (router m 1) cells are ports to
# CuTe DSL with inline PTX of kernels from vjeux's okc-2026 muse_bf16_proj.py (https://github.com/vjeux/okc-2026,
# commit f35a41e), Apache License 2.0, Copyright the original author. Changed: rewritten in CuTe DSL with inline PTX;
# their data layouts, launch shapes and instruction choices follow the original.


# ===== BEGIN jy_qkv_gate_m128 =====
import math
from typing import Tuple, Type
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.cute.runtime import from_dlpack
import cutlass.utils.hopper_helpers as sm90_utils


from typing import Optional
from cutlass.base_dsl import dsl_user_op as qkv_gate_m128_dsl_user_op
from cutlass._mlir.dialects import llvm as qkv_gate_m128_llvm

@qkv_gate_m128_dsl_user_op
def qkv_gate_m128_vector_copy(src, dst, *, loc=None, ip=None):
    qkv_gate_m128_llvm.inline_asm(None, [src.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip), dst.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)], '{ .reg .b32 a,b,c,d; ld.shared.v4.b32 {a,b,c,d}, [$0]; st.global.v4.b32 [$1], {a,b,c,d}; }', 'r,l,~{memory}', has_side_effects=True, loc=loc, ip=ip)

@qkv_gate_m128_dsl_user_op
def qkv_gate_m128_wait_cluster(ptr, phase, *, loc=None, ip=None):
    qkv_gate_m128_llvm.inline_asm(None, [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip), cutlass.Uint32(phase).ir_value(loc=loc, ip=ip)], '{ .reg .pred p; WAIT${:uid}: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT${:uid}; }', 'r,r,~{memory}', has_side_effects=True, loc=loc, ip=ip)

@qkv_gate_m128_dsl_user_op
def qkv_gate_m128_float_bits(value, *, loc=None, ip=None):
    return cutlass.Int32(qkv_gate_m128_llvm.bitcast(cutlass.Int32.mlir_type, value.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))

@qkv_gate_m128_dsl_user_op
def qkv_gate_m128_wait_nohint(bar, phase, *, loc=None, ip=None):
    qkv_gate_m128_llvm.inline_asm(None, [bar.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip), cutlass.Int32(phase).ir_value(loc=loc, ip=ip)], '{ .reg .pred p; WAIT${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra WAIT${:uid}; }', 'r,r,~{memory}', has_side_effects=True, loc=loc, ip=ip)

class qkv_gate_m128_M2Gemm:

    def __init__(self, acc_dtype: type[cutlass.Numeric], tile_shape_mn: tuple[int, int], cluster_shape_mn: tuple[int, int], swizzle_size: int, raster_along_m: bool):
        self.acc_dtype = acc_dtype
        self.cluster_shape_mn = cluster_shape_mn
        self.swizzle_size = swizzle_size
        self.raster_along_m = raster_along_m
        self.mma_inst_shape_mn = None
        self.tile_shape_mnk = (*tile_shape_mn, 1)
        self.atom_layout_mnk = (2, 1, 1)
        self.num_mcast_ctas_a = None
        self.num_mcast_ctas_b = None
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.tiled_mma = None
        self.occupancy = 1
        self.num_dma_warp_groups = 1
        self.num_mma_warp_groups = math.prod(self.atom_layout_mnk)
        self.num_warps_per_warp_group = 4
        self.num_threads_per_warp_group = self.num_warps_per_warp_group * 32
        self.threads_per_cta = (self.num_dma_warp_groups + self.num_mma_warp_groups) * self.num_threads_per_warp_group
        self.load_warp_id = 0
        self.epi_store_warp_id = self.num_dma_warp_groups * self.num_warps_per_warp_group
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.smem_capacity = utils.get_smem_capacity_in_bytes('sm_90')
        self.ab_stage = None
        self.epi_stage = None
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.epi_smem_layout_staged = None
        self.epi_tile = None
        self.shared_storage = None
        self.buffer_align_bytes = 1024
        self.num_mma_threads = self.num_mma_warp_groups * self.num_threads_per_warp_group
        self.epilog_sync_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.num_mma_threads)

    def _setup_attributes(self):
        if self.tile_shape_mnk[0] not in [64, 128]:
            raise ValueError('CTA tile shape M must be 64/128')
        if self.tile_shape_mnk[1] not in [64, 128, 256]:
            raise ValueError('CTA tile shape N must be 64/128/256')
        self.tiled_mma = sm90_utils.make_trivial_tiled_mma(self.a_dtype, self.b_dtype, self.a_layout.sm90_mma_major_mode(), self.b_layout.sm90_mma_major_mode(), self.acc_dtype, self.atom_layout_mnk, tiler_mn=(64, self.tile_shape_mnk[1]))
        mma_inst_shape_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.tile_shape_mnk = (self.tile_shape_mnk[0], self.tile_shape_mnk[1], mma_inst_shape_k * mma_inst_tile_k)
        self.cta_layout_mnk = cute.make_layout((*self.cluster_shape_mn, 1))
        self.num_mcast_ctas_a = self.cluster_shape_mn[1]
        self.num_mcast_ctas_b = self.cluster_shape_mn[0]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        is_cooperative = self.atom_layout_mnk == (2, 1, 1)
        self.epi_tile = self._sm90_compute_tile_shape_or_override(self.tile_shape_mnk, self.c_dtype, is_cooperative=is_cooperative)
        self.ab_stage, self.epi_stage = self._compute_stages(self.tile_shape_mnk, self.a_dtype, self.b_dtype, self.epi_tile, self.c_dtype, self.smem_capacity, self.occupancy)
        self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged = self._make_smem_layouts(self.tile_shape_mnk, self.epi_tile, self.a_dtype, self.a_layout, self.b_dtype, self.b_layout, self.ab_stage, self.c_dtype, self.c_layout, self.epi_stage)

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, packed_weight: cute.Tensor, max_active_clusters: cutlass.Constexpr, stream: cuda.CUstream):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.a_layout = utils.LayoutEnum.from_tensor(a)
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self.c_layout = utils.LayoutEnum.from_tensor(c)
        if cutlass.const_expr(self.a_dtype.width == 16 and self.a_dtype != self.b_dtype):
            raise TypeError(f'Type mismatch: {self.a_dtype} != {self.b_dtype}')
        if cutlass.const_expr(self.a_dtype.width != self.b_dtype.width):
            raise TypeError(f'Type width mismatch: {self.a_dtype.width} != {self.b_dtype.width}')
        if cutlass.const_expr(self.a_dtype.width != 16 and self.a_dtype.width != 8):
            raise TypeError('a_dtype should be float16, float8, or int8 ')
        self._setup_attributes()
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(a, self.a_smem_layout_staged, (self.tile_shape_mnk[0], self.tile_shape_mnk[2]), self.cluster_shape_mn[1])
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(b, self.b_smem_layout_staged, (self.tile_shape_mnk[1], self.tile_shape_mnk[2]), self.cluster_shape_mn[0])
        tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(c, self.epi_smem_layout_staged, self.epi_tile)
        tile_sched_params, grid = self._compute_grid(c, self.tile_shape_mnk, self.cluster_shape_mn, self.swizzle_size, self.raster_along_m, max_active_clusters)

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes]
            recv: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 6144], 128]
            rbar: cute.struct.MemRange[cutlass.Uint64, 1]
        self.shared_storage = SharedStorage
        self.kernel(tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_c, tma_tensor_c, self.tiled_mma, self.cta_layout_mnk, self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged, tile_sched_params, packed_weight, c).launch(grid=(36, 1, 3), block=[self.threads_per_cta, 1, 1], cluster=(1, 1, 3), min_blocks_per_mp=1, stream=stream)
        return

    @cute.kernel
    def kernel(self, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor, tma_atom_c: cute.CopyAtom, mC_mnl: cute.Tensor, tiled_mma: cute.TiledMma, cta_layout_mnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout, epi_smem_layout_staged: cute.ComposedLayout, tile_sched_params: utils.PersistentTileSchedulerParams, packed_weight: cute.Tensor, output: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_c)
        cta_rank_in_cluster = 0
        ks = cute.arch.block_idx()[2]
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)
        a_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=1)
        b_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=0)
        a_mcast_mask = a_mcast_mask if self.is_a_mcast else 0
        b_mcast_mask = b_mcast_mask if self.is_b_mcast else 0
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        tma_copy_bytes = cute.size_in_bytes(self.a_dtype, a_smem_layout) + cute.size_in_bytes(self.b_dtype, b_smem_layout)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()
        mainloop_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        consumer_arrive_cnt = mcast_size * self.num_mma_warp_groups * self.num_warps_per_warp_group
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_arrive_cnt)
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(barrier_storage=mainloop_pipeline_array_ptr, num_stages=self.ab_stage, producer_group=mainloop_pipeline_producer_group, consumer_group=mainloop_pipeline_consumer_group, tx_count=tma_copy_bytes, cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)), defer_sync=True)
        recv = storage.recv.get_tensor(cute.make_layout(6144))
        rbar = storage.rbar.data_ptr()
        if tidx == 0:
            cute.arch.mbarrier_init(rbar, 1)
            cute.arch.mbarrier_arrive_and_expect_tx(rbar, 2 * ((10 - ks) // 3) * 4096)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        ostage = storage.sA.get_tensor(cute.make_layout((128, 64), stride=(72, 1)))
        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.tile_shape_mnk, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.tile_shape_mnk, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.tile_shape_mnk, (None, None, 0)), (None, None, None))
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        a_cta_crd = cluster_coord_mnk[1]
        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(tma_atom_a, a_cta_crd, a_cta_layout, cute.group_modes(sA, 0, 2), cute.group_modes(gA_mkl, 0, 2))
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(tma_atom_b, b_cta_crd, b_cta_layout, cute.group_modes(sB, 0, 2), cute.group_modes(gB_nkl, 0, 2))
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        mma_warp_group_thread_layout = cute.make_layout(self.num_mma_warp_groups, stride=self.num_threads_per_warp_group)
        thr_mma = tiled_mma.get_slice(mma_warp_group_thread_layout(warp_group_idx - self.num_dma_warp_groups))
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        tCgC = thr_mma.partition_C(gC_mnl)
        acc_shape = tCgC.shape[:3]
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        total_k_tiles = cute.size(gA_mkl, mode=[3])
        k_begin = ks * total_k_tiles // 3
        k_tile_cnt = (ks + 1) * total_k_tiles // 3 - k_begin
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        is_dma_warp_group = warp_group_idx < self.num_dma_warp_groups
        if is_dma_warp_group:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
        if warp_idx == self.load_warp_id:
            tile_sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, (cutlass.Int32(0), cutlass.Int32(0), cute.arch.block_idx()[0]), (cutlass.Int32(36), cutlass.Int32(1), cutlass.Int32(1)))
            work_tile = tile_sched.initial_work_tile_info()
            mainloop_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                tAgA_mkl = tAgA[None, tile_coord_mnl[0], None, tile_coord_mnl[2]]
                tBgB_nkl = tBgB[None, tile_coord_mnl[1], None, tile_coord_mnl[2]]
                mainloop_producer_state.reset_count()
                for k_tile in range(k_tile_cnt):
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)
                    tAgA_k = tAgA_mkl[None, mainloop_producer_state.count + k_begin]
                    tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                    tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                    tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                    cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                    with cute.arch.elect_one():
                        packed_offset = (tile_coord_mnl[1] * total_k_tiles + k_begin + k_tile) * 4096
                        src = cute.make_tensor(packed_weight.iterator + packed_offset, cute.make_layout(4096))
                        raw_b = storage.sB.get_tensor(b_smem_layout_staged.outer)
                        raw_stage = raw_b[None, None, mainloop_producer_state.index]
                        dst = cute.make_tensor(raw_stage.iterator, cute.make_layout(4096))
                        atom = cute.make_copy_atom(cute.nvgpu.cpasync.CopyBulkG2SOp(), self.b_dtype, num_bits_per_copy=65536)
                        cute.copy(atom, src, dst, mbar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state))
                    mainloop_pipeline.producer_commit(mainloop_producer_state)
                    mainloop_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
        if not is_dma_warp_group:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)
            tile_sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, (cutlass.Int32(0), cutlass.Int32(0), cute.arch.block_idx()[0]), (cutlass.Int32(36), cutlass.Int32(1), cutlass.Int32(1)))
            work_tile = tile_sched.initial_work_tile_info()
            mainloop_consumer_read_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
            mainloop_consumer_release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
            num_k_blocks = cute.size(tCrA, mode=[2])
            k_pipe_mmas = 1
            prologue_mma_cnt = min(k_pipe_mmas, k_tile_cnt)
            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                gC_mnl_slice = gC_mnl[None, None, *tile_coord_mnl]
                mainloop_consumer_read_state.reset_count()
                mainloop_consumer_release_state.reset_count()
                accumulators.fill(0.0)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                cute.nvgpu.warpgroup.fence()
                for k_tile in range(prologue_mma_cnt):
                    qkv_gate_m128_wait_nohint(mainloop_pipeline_array_ptr + mainloop_consumer_read_state.index, mainloop_consumer_read_state.phase)
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                        cute.gemm(tiled_mma, accumulators, tCrA[k_block_coord], tCrB[k_block_coord], accumulators)
                    cute.nvgpu.warpgroup.commit_group()
                    mainloop_consumer_read_state.advance()
                for k_tile in range(prologue_mma_cnt, k_tile_cnt):
                    qkv_gate_m128_wait_nohint(mainloop_pipeline_array_ptr + mainloop_consumer_read_state.index, mainloop_consumer_read_state.phase)
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                        cute.gemm(tiled_mma, accumulators, tCrA[k_block_coord], tCrB[k_block_coord], accumulators)
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)
                    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
                    mainloop_consumer_release_state.advance()
                    mainloop_consumer_read_state.advance()
                cute.nvgpu.warpgroup.wait_group(0)
                for k_tile in range(prologue_mma_cnt):
                    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
                    mainloop_consumer_release_state.advance()
                self.epilog_sync_barrier.arrive_and_wait()
                local_tid = tidx - 128
                unit = local_tid // 32
                lane = local_tid % 32
                owner = unit % 3
                flat_acc = cute.make_tensor(accumulators.iterator, cute.make_layout(32))
                cute.arch.cluster_wait()
                if owner != ks:
                    slot = (ks - (ks > owner).to(cutlass.Int32)) * 3 + unit // 3
                    for j4 in cutlass.range_constexpr(8):
                        idx = slot * 1024 + lane * 4 + j4 * 128
                        values = tuple((qkv_gate_m128_float_bits(flat_acc[j4 * 4 + q]) for q in range(4)))
                        cute.arch.store_async_dsmem(recv.iterator + cute.assume(idx, divby=4), values, rbar, owner)
                qkv_gate_m128_wait_cluster(rbar, 0)
                if owner == ks:
                    for peer in cutlass.range_constexpr(2):
                        for j4 in cutlass.range_constexpr(8):
                            idx = (peer * 3 + unit // 3) * 1024 + lane * 4 + j4 * 128
                            for q in cutlass.range_constexpr(4):
                                flat_acc[j4 * 4 + q] += recv[idx + q]
                if owner == ks:
                    store_thr = tiled_mma.get_slice(local_tid)
                    store_shared = store_thr.partition_C(ostage)
                    store_values = cute.make_rmem_tensor_like(accumulators, self.c_dtype)
                    store_values.store(accumulators.load().to(self.c_dtype))
                    cute.autovec_copy(store_values, store_shared)
                    cute.arch.sync_warp()
                    lane = local_tid % 32
                    warp = local_tid // 32
                    for chunk in cutlass.range_constexpr(4):
                        e = lane + chunk * 32
                        row = warp * 16 + e // 8
                        col = e % 8 * 8
                        src = cute.make_tensor(ostage.iterator + row * 72 + col, cute.make_layout(8))
                        dst = cute.make_tensor(output.iterator + (tile_coord_mnl[0] * 128 + row) * output.stride[0] + (tile_coord_mnl[1] * 64 + col) * output.stride[1], cute.make_layout(8))
                        qkv_gate_m128_vector_copy(src.iterator, dst.iterator)
                    cute.arch.sync_warp()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

    @staticmethod
    def _compute_stages(tile_shape_mnk: tuple[int, int, int], a_dtype: type[cutlass.Numeric], b_dtype: type[cutlass.Numeric], epi_tile: tuple[int, int], c_dtype: type[cutlass.Numeric], smem_capacity: int, occupancy: int) -> tuple[int, int]:
        a_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        b_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        ab_bytes_per_stage = cute.size(a_shape) * a_dtype.width // 8 + cute.size(b_shape) * b_dtype.width // 8
        c_bytes_per_stage = cute.size(epi_tile) * c_dtype.width // 8
        epi_stage = 4
        epi_bytes = c_bytes_per_stage * epi_stage
        mbar_helpers_bytes = 1024
        ab_stage = (smem_capacity // occupancy - (mbar_helpers_bytes + epi_bytes)) // ab_bytes_per_stage
        return (7, epi_stage)

    @staticmethod
    def _sm90_compute_tile_shape_or_override(tile_shape_mnk: tuple[int, int, int], element_type: type[cutlass.Numeric], is_cooperative: bool=False, epi_tile_override: Optional[tuple[int, int]]=None) -> tuple[int, int]:
        if epi_tile_override is not None:
            return epi_tile_override
        if is_cooperative:
            tile_m = min(128, cute.size(tile_shape_mnk, mode=[0]))
            tile_n = min(32, cute.size(tile_shape_mnk, mode=[1]))
            return (tile_m, tile_n)
        else:
            n_perf = 64 if element_type.width == 8 else 32
            tile_m = min(64, cute.size(tile_shape_mnk, mode=[0]))
            tile_n = min(n_perf, cute.size(tile_shape_mnk, mode=[1]))
            return (tile_m, tile_n)

    @staticmethod
    def _make_smem_layouts(tile_shape_mnk: tuple[int, int, int], epi_tile: tuple[int, int], a_dtype: type[cutlass.Numeric], a_layout: utils.LayoutEnum, b_dtype: type[cutlass.Numeric], b_layout: utils.LayoutEnum, ab_stage: int, c_dtype: type[cutlass.Numeric], c_layout: utils.LayoutEnum, epi_stage: int) -> tuple[cute.ComposedLayout, cute.ComposedLayout, cute.ComposedLayout]:
        a_smem_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        a_is_k_major = a_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
        b_is_k_major = b_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
        a_major_mode_size = tile_shape_mnk[2 if a_is_k_major else 0]
        a_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(a_layout, a_dtype, a_major_mode_size), a_dtype)
        a_smem_layout_staged = cute.tile_to_shape(a_smem_layout_atom, cute.append(a_smem_shape, ab_stage), order=(0, 1, 2) if a_is_k_major else (1, 0, 2))
        b_smem_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        b_major_mode_size = tile_shape_mnk[2 if b_is_k_major else 1]
        b_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(b_layout, b_dtype, b_major_mode_size), b_dtype)
        b_smem_layout_staged = cute.tile_to_shape(b_smem_layout_atom, cute.append(b_smem_shape, ab_stage), order=(0, 1, 2) if b_is_k_major else (1, 0, 2))
        c_smem_shape = epi_tile
        c_major_mode_size = epi_tile[1] if c_layout.is_n_major_c() else epi_tile[0]
        c_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(c_layout, c_dtype, c_major_mode_size), c_dtype)
        epi_smem_layout_staged = cute.tile_to_shape(c_smem_layout_atom, cute.append(c_smem_shape, epi_stage), order=(1, 0, 2) if c_layout.is_m_major_c() else (0, 1, 2))
        return (a_smem_layout_staged, b_smem_layout_staged, epi_smem_layout_staged)

    @staticmethod
    def _compute_grid(c: cute.Tensor, tile_shape_mnk: tuple[int, int, int], cluster_shape_mn: tuple[int, int], swizzle_size: int, raster_along_m: bool, max_active_clusters: cutlass.Constexpr) -> tuple[int, int, int]:
        c_shape = cute.slice_(tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[0, (None, None, None)].shape
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        tile_sched_params = utils.PersistentTileSchedulerParams(num_ctas_mnl, cluster_shape_mnl, swizzle_size, raster_along_m)
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)
        return (tile_sched_params, grid)

    @staticmethod
    def _make_tma_store_atoms_and_tensors(tensor_c: cute.Tensor, epi_smem_layout_staged: cute.ComposedLayout, epi_tile: tuple[int, int]) -> tuple[cute.CopyAtom, cute.Tensor]:
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cute.nvgpu.cpasync.make_tiled_tma_atom(cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(), tensor_c, epi_smem_layout, epi_tile)
        return (tma_atom_c, tma_tensor_c)

    @staticmethod
    def _make_tma_atoms_and_tensors(tensor: cute.Tensor, smem_layout_staged: cute.ComposedLayout, smem_tile: tuple[int, int], mcast_dim: int) -> tuple[cute.CopyAtom, cute.Tensor]:
        op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp() if mcast_dim == 1 else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        tma_atom, tma_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(op, tensor, smem_layout, smem_tile, num_multicast=mcast_dim)
        return (tma_atom, tma_tensor)

    @staticmethod
    def is_valid_dtypes(a_dtype: Type[cutlass.Numeric], b_dtype: Type[cutlass.Numeric], acc_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], a_major: str, b_major: str) -> bool:
        is_valid = True
        valid_ab_dtypes = {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.Uint8, cutlass.Int8}
        if a_dtype not in valid_ab_dtypes:
            is_valid = False
        if b_dtype not in valid_ab_dtypes:
            is_valid = False
        if a_dtype.width == 16 and a_dtype != b_dtype:
            is_valid = False
        if a_dtype.width != b_dtype.width:
            is_valid = False
        if not a_dtype.is_same_kind(b_dtype):
            is_valid = False
        if a_dtype.width == 8 and a_major != 'k' or (b_dtype.width == 8 and b_major != 'k'):
            is_valid = False
        acc_ab_compatibility = {cutlass.Float32: {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Uint8, cutlass.Int8}}
        if a_dtype not in acc_ab_compatibility[acc_dtype]:
            is_valid = False
        acc_c_compatibility = {cutlass.Float32: {cutlass.Float32, cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float32, cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Float32, cutlass.Float16, cutlass.Int32, cutlass.Int8, cutlass.Uint8}}
        if c_dtype not in acc_c_compatibility[acc_dtype]:
            is_valid = False
        return is_valid

    @staticmethod
    def is_valid_tensor_alignment(m: int, n: int, k: int, l: int, ab_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], a_major: str, b_major: str, c_major: str) -> bool:
        is_valid = True

        def check_contigous_16B_alignment(dtype, is_mode0_major, tensor_shape):
            major_mode_idx = 0 if is_mode0_major else 1
            num_major_elements = tensor_shape[major_mode_idx]
            num_contiguous_elements = 16 * 8 // dtype.width
            return num_major_elements % num_contiguous_elements == 0
        if not check_contigous_16B_alignment(ab_dtype, a_major == 'm', (m, k, l)) or not check_contigous_16B_alignment(ab_dtype, b_major == 'n', (n, k, l)) or (not check_contigous_16B_alignment(c_dtype, c_major == 'm', (m, n, l))):
            is_valid = False
        return is_valid

class qkv_gate_m128_BulkPack:

    @cute.jit
    def __call__(self, weight: cute.Tensor, packed: cute.Tensor, stream: cuda.CUstream):
        layout = sm90_utils.make_smem_layout_b(utils.LayoutEnum.ROW_MAJOR, (128, 64, 64), cutlass.BFloat16, 1)
        self.kernel(weight, packed, layout).launch(grid=(36, 128, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, weight: cute.Tensor, packed: cute.Tensor, layout: cute.ComposedLayout):
        tid, _, _ = cute.arch.thread_idx()
        row_tile, k_tile, _ = cute.arch.block_idx()
        for chunk in cutlass.range(32, unroll=1):
            linear = chunk * 128 + tid
            row, col = (linear // 64, linear % 64)
            byte_offset = layout.outer((row, col, 0)) * 2
            physical = (byte_offset ^ byte_offset >> 3 & 112) // 2
            packed[(row_tile * 128 + k_tile) * 4096 + physical] = weight[row_tile * 64 + row, k_tile * 64 + col]

def build_qkv_gate_m128(weight, m=None, n=None, k=None):
    m = 128 if m is None else int(m)
    n = 2304 if n is None else int(n)
    k = 8192 if k is None else int(k)
    if (m, n, k) != (128, 2304, 8192):
        return None
    prepared = weight.contiguous()
    packed = torch.empty((n * k,), device=weight.device, dtype=torch.bfloat16)
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    cw = from_dlpack(prepared.unsqueeze(0).permute(1, 2, 0), assumed_align=16)
    cp = from_dlpack(packed, assumed_align=16)
    pack = cute.compile(qkv_gate_m128_BulkPack(), from_dlpack(prepared, assumed_align=16), cp, stream)
    pack(from_dlpack(prepared, assumed_align=16), cp, stream)
    sx = torch.zeros((1, m, k), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    sy = torch.empty((1, m, n), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    cx, cy = (from_dlpack(sx, assumed_align=16), from_dlpack(sy, assumed_align=16))
    gemm = qkv_gate_m128_M2Gemm(cutlass.Float32, (128, 64), (1, 1), 1, True)
    active = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
    compiled = cute.compile(gemm, cx, cw, cy, cp, active, stream)
    compiled(cx, cw, cy, cp, stream)

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared.device:
            raise ValueError('input does not match prepared projection')
        x = x.contiguous()
        y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        compiled(from_dlpack(x.unsqueeze(0).permute(1, 2, 0), assumed_align=16), cw, from_dlpack(y.unsqueeze(0).permute(1, 2, 0), assumed_align=16), cp, cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    return runner


from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.base_dsl import dsl_user_op as o_m008_dsl_user_op
from cutlass._mlir import ir as o_m008_ir
from cutlass._mlir.dialects import llvm as o_m008_llvm

@o_m008_dsl_user_op
def o_m008_load4(ptr, stream=False, *, loc=None, ip=None):
    op = 'ld.global.nc.L1::no_allocate.v4.u32' if stream else 'ld.global.nc.v4.u32'
    result = o_m008_llvm.inline_asm(o_m008_ir.Type.parse('!llvm.struct<(i32, i32, i32, i32)>'), [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)], op + ' {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', has_side_effects=True, loc=loc, ip=ip)
    return tuple((cutlass.Uint32(o_m008_llvm.extractvalue(cutlass.Uint32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4)))

@o_m008_dsl_user_op
def o_m008_mma(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    args = [v.ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)]
    result = o_m008_llvm.inline_asm(o_m008_ir.Type.parse('!llvm.struct<(f32, f32, f32, f32)>'), args, 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};', '=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f', has_side_effects=True, loc=loc, ip=ip)
    return tuple((cutlass.Float32(o_m008_llvm.extractvalue(cutlass.Float32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4)))

class o_m008_ShortMma:

    def __init__(self, m, n, k):
        self.m, self.n, self.k = (m, n, k)
        self.steps = k // 32
        self.sw = self.steps // 16

    @cute.jit
    def __call__(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        self.kernel(w, x, y).launch(grid=(self.n // 16, cute.ceil_div(self.m, 8), 1), block=(512, 1, 1), min_blocks_per_mp=4, preferred_smem_carveout=25, stream=stream)

    @cute.kernel
    def kernel(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        tile, tb, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.m <= 8):
            tb = 0
        lane, warp = (tid % 32, tid // 32)
        aa = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Uint32)
        xx = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Uint32)
        acc = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)
        acc.fill(0.0)
        for s in cutlass.range(self.sw, unroll=1):
            step = warp * self.sw + s
            token = tb * 8 + lane // 4
            if cutlass.const_expr(self.m % 8 == 0) or token < self.m:
                xv = o_m008_load4(x.iterator + token * self.k + step * 32 + lane % 4 * 8)
                for q in cutlass.range_constexpr(4):
                    xx[q] = xv[q]
            else:
                for q in cutlass.range_constexpr(4):
                    xx[q] = cutlass.Uint32(0)
            for half in cutlass.range_constexpr(2):
                av = o_m008_load4(w.iterator + (tile * self.steps + step) * 512 + lane * 8 + half * 256, True)
                for q in cutlass.range_constexpr(4):
                    aa[half, q] = av[q]
            for kh in cutlass.range_constexpr(2):
                q = kh * 2
                c = o_m008_mma(aa[0, q], aa[1, q], aa[0, q + 1], aa[1, q + 1], xx[q], xx[q + 1], acc[0], acc[1], acc[2], acc[3])
                for i in cutlass.range_constexpr(4):
                    acc[i] = c[i]
        allocator = utils.SmemAllocator()
        red = allocator.allocate_tensor(cutlass.Float32, cute.make_layout(15 * 128))
        if warp > 0:
            for q in cutlass.range_constexpr(4):
                red[(warp - 1) * 128 + q * 32 + lane] = acc[q]
        cute.arch.barrier()
        if warp == 0:
            for other in cutlass.range_constexpr(1, 16):
                for q in cutlass.range_constexpr(4):
                    acc[q] += red[(other - 1) * 128 + q * 32 + lane]
            for q in cutlass.range_constexpr(4):
                token = tb * 8 + 2 * (lane % 4) + q % 2
                row = tile * 16 + lane // 4 + q // 2 * 8
                if cutlass.const_expr(self.m % 8 == 0) or token < self.m:
                    y[token, row] = acc[q].to(cutlass.BFloat16)

def o_m008_build_bf16(weight, m=None, n=None, k=None):
    m = 8 if m is None else int(m)
    n = 8192 if n is None else int(n)
    k = 1024 if k is None else int(k)
    if m < 1 or n < 16 or n > weight.shape[0] or n % 16 or (k < 512) or (k > weight.shape[1]) or k % 512:
        raise ValueError('invalid short-K O dimensions')
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError('O weights must be CUDA BF16')
    packed = weight[:n, :k].contiguous().view(n // 16, 2, 8, k // 32, 4, 8).permute(0, 3, 1, 2, 4, 5).contiguous().view(-1)
    cw = from_dlpack(packed, assumed_align=16)
    sx = torch.empty((m, k), dtype=torch.bfloat16, device=weight.device)
    sy = torch.empty((m, n), dtype=torch.bfloat16, device=weight.device)
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    compiled = cute.compile(o_m008_ShortMma(m, n, k), cw, from_dlpack(sx, assumed_align=16), from_dlpack(sy, assumed_align=16), stream)

    def runner(x):
        if x.shape != (m, k) or x.dtype != torch.bfloat16 or x.device != packed.device:
            raise ValueError('O input shape/dtype/device mismatch')
        xx = x.contiguous()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        compiled(cw, from_dlpack(xx, assumed_align=16), from_dlpack(out, assumed_align=16), cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return out
    return runner


o_m008_U32, o_m008_I32, o_m008_F32, o_m008_I64 = cutlass.Uint32, cutlass.Int32, cutlass.Float32, cutlass.Int64
o_m008_KW, o_m008_MINB = 4, 4


def o_m008_asm(res, asm, cons, *vals, side=False, loc=None, ip=None):
    ins = [v.ir_value(loc=loc, ip=ip) for v in vals]
    if not res:
        o_m008_llvm.inline_asm(None, ins, asm, cons, has_side_effects=True, loc=loc, ip=ip)
        return None
    if len(res) == 1:
        return res[0](o_m008_llvm.inline_asm(res[0].mlir_type, ins, asm, cons, has_side_effects=side, loc=loc, ip=ip))
    st = o_m008_ir.Type.parse('!llvm.struct<(' + ','.join(str(t.mlir_type) for t in res) + ')>')
    r = o_m008_llvm.inline_asm(st, ins, asm, cons, has_side_effects=side, loc=loc, ip=ip)
    return tuple(t(o_m008_llvm.extractvalue(t.mlir_type, r, [i], loc=loc, ip=ip)) for i, t in enumerate(res))


@o_m008_dsl_user_op
def o_m008_ld(addr, n, hint='', *, loc=None, ip=None):
    regs = ','.join('$' + str(i) for i in range(n))
    r = o_m008_asm((o_m008_U32,) * n, f'ld.global.nc{hint}.v{n}.u32 {{{regs}}}, [${n}];', ','.join(['=r'] * n + ['l']),
                   o_m008_I64(addr), loc=loc, ip=ip)
    return r


@o_m008_dsl_user_op
def o_m008_ldp(addr, pred, *, loc=None, ip=None):
    return o_m008_asm((o_m008_U32,) * 4, '{ .reg .pred p; setp.ne.b32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; '
                      'mov.b32 $2, 0; mov.b32 $3, 0; @p ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4]; }', '=r,=r,=r,=r,l,r',
                      o_m008_I64(addr), o_m008_I32(pred), loc=loc, ip=ip)


@o_m008_dsl_user_op
def o_m008_popb(p, *, loc=None, ip=None):
    return o_m008_asm((o_m008_U32,), '{ .reg .pred q; .reg .b32 m; setp.ne.b32 q, $1, 0; '
                      'vote.sync.ballot.b32 m, q, 0xffffffff; popc.b32 $0, m; }', '=r,r', o_m008_I32(p), side=True,
                      loc=loc, ip=ip)


@o_m008_dsl_user_op
def o_m008_prmt(a, b, sel, *, loc=None, ip=None):
    return o_m008_asm((o_m008_U32,), f'prmt.b32 $0, $1, $2, {sel};', '=r,r,r', a, b, loc=loc, ip=ip)


@o_m008_dsl_user_op
def o_m008_rotl4(v, *, loc=None, ip=None):
    return o_m008_asm((o_m008_U32,), 'shf.l.wrap.b32 $0, $1, $1, 4;', '=r,r', v, loc=loc, ip=ip)


@o_m008_dsl_user_op
def o_m008_hmma(c, a, b0, b1, *, loc=None, ip=None):
    return o_m008_asm((o_m008_F32,) * 4, 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, '
                      '{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};', '=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3', *a, b0, b1, *c,
                      loc=loc, ip=ip)


@o_m008_dsl_user_op
def o_m008_st2(addr, v0, v1, *, loc=None, ip=None):
    o_m008_asm((), '{ .reg .b32 r; cvt.rn.bf16x2.f32 r, $2, $1; st.global.b32 [$0], r; }', 'l,f,f,~{memory}',
               o_m008_I64(addr), v0, v1, loc=loc, ip=ip)


def o_m008_decode(r, base4):
    d = []
    for h in range(2):
        nw, lw0, lw1 = r[4 + h], r[2 * h], r[2 * h + 1]
        ha = (nw & 0x87878787) + base4
        hb = (o_m008_rotl4(nw) & 0x87878787) + base4
        d += [o_m008_prmt(lw0, ha, 0x5140), o_m008_prmt(lw0, ha, 0x7362), o_m008_prmt(lw1, hb, 0x5140),
              o_m008_prmt(lw1, hb, 0x7362)]
    return d


class o_m008_F12:
    def __init__(self, m, n, k):
        self.m, self.n, self.k = m, n, k
        self.T, self.S = n // 16, k // 32
        self.J = self.S // o_m008_KW
        self.NG = (m + 7) // 8

    @cute.jit
    def __call__(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, base4: cutlass.Uint32, stream: cuda.CUstream):
        self.kernel(wb, x, y, base4).launch(grid=(self.T, 1, 1), block=(self.J * 32, 1, 1),
                                            max_number_threads=(self.J * 32, 1, 1), min_blocks_per_mp=o_m008_MINB,
                                            preferred_smem_carveout=25, stream=stream)

    @cute.kernel
    def kernel(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        t, _, _ = cute.arch.block_idx()
        lane, jw = tid % 32, tid // 32
        g, tq = lane // 4, lane % 4
        kw, NG = o_m008_KW, self.NG
        region = wb.iterator.toint() + o_m008_I64(t * (256 + self.S * 768))
        e0, e1 = o_m008_ld(region + lane * 8, 2)
        raw = []
        for c in cutlass.range_constexpr(kw):
            ub = region + 256 + (jw * kw + c) * 768
            raw.append(o_m008_ld(ub + lane * 16, 4, '.L1::no_allocate') + o_m008_ld(ub + 512 + lane * 8, 2,
                                                                                     '.L1::no_allocate'))
        xr = {}
        for c in cutlass.range_constexpr(kw):
            for j in cutlass.range_constexpr(NG):
                tok = 8 * j + g
                xp = x.iterator.toint() + o_m008_I64((tok * self.k + (jw * kw + c) * 32 + tq * 8) * 2)
                xr[c, j] = o_m008_ldp(xp, (tok < self.m).to(o_m008_I32))
        acc = cute.make_rmem_tensor(cute.make_layout(NG * 4), o_m008_F32)
        acc.fill(0.0)
        for c in cutlass.range_constexpr(kw):
            d = o_m008_decode(raw[c], base4)
            for s in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(NG):
                    v4 = o_m008_hmma([acc[j * 4 + i] for i in range(4)], [d[2 * s], d[4 + 2 * s], d[2 * s + 1],
                                                                           d[5 + 2 * s]],
                                     xr[c, j][2 * s], xr[c, j][2 * s + 1])
                    for i in cutlass.range_constexpr(4):
                        acc[j * 4 + i] = v4[i]
        ew = ((e0 >> 16) & 0x1F).to(o_m008_I32)
        okv = (e0 >> 31) != 0
        start = o_m008_I32(o_m008_popb((okv & (ew < jw)).to(o_m008_I32)))
        cnt = o_m008_I32(o_m008_popb((okv & (ew == jw)).to(o_m008_I32)))
        cor = cute.make_rmem_tensor(cute.make_layout(NG * 4), o_m008_F32)
        cor.fill(0.0)
        cot = cute.make_rmem_tensor(cute.make_layout(NG * 4), o_m008_F32)
        cot.fill(0.0)
        for e in cutlass.range(start, start + cnt, unroll=1):
            p = o_m008_U32(cute.arch.shuffle_sync(e0, e))
            tv = o_m008_U32(cute.arch.shuffle_sync(e1, e))
            i = p & 15
            uc = (p >> 4) & 7
            sh = (i & 1) * 16
            mine = ((p >> 7) & 31) == lane
            wt = cutlass.select_(mine, (tv & 0xFFFF) << sh, o_m008_U32(0))
            wd = cutlass.select_(mine, (tv >> 16) << sh, o_m008_U32(0))
            ar = ((i >> 3) & 1) + ((i >> 1) & 1) * 2
            hs = ((i >> 2) & 1) != 0
            at, ad = [], []
            for q in cutlass.range_constexpr(4):
                at.append(cutlass.select_(ar == q, wt, o_m008_U32(0)))
                ad.append(cutlass.select_(ar == q, wd, o_m008_U32(0)))
            for j in cutlass.range_constexpr(self.NG):
                bx = [[], []]
                for h in cutlass.range_constexpr(2):
                    for c in cutlass.range_constexpr(o_m008_KW):
                        bx[h].append(cutlass.select_(hs, xr[c, j][2 + h], xr[c, j][h]))
                for lb in cutlass.range_constexpr(o_m008_KW.bit_length() - 1):
                    bit = (uc & (1 << lb)) != 0
                    nx = [[], []]
                    for h in cutlass.range_constexpr(2):
                        for q in cutlass.range_constexpr(o_m008_KW >> (lb + 1)):
                            nx[h].append(cutlass.select_(bit, bx[h][2 * q + 1], bx[h][2 * q]))
                    bx = nx
                v4 = o_m008_hmma([cot[j * 4 + q] for q in range(4)], at, bx[0][0], bx[1][0])
                w4 = o_m008_hmma([cor[j * 4 + q] for q in range(4)], ad, bx[0][0], bx[1][0])
                for q in cutlass.range_constexpr(4):
                    cot[j * 4 + q] = v4[q]
                    cor[j * 4 + q] = w4[q]
        for q in cutlass.range_constexpr(NG * 4):
            acc[q] = (acc[q] + cor[q]) + cot[q]
        na = NG * 4
        red = utils.SmemAllocator().allocate_tensor(o_m008_F32, cute.make_layout((self.J - 1) * na * 32))
        if jw > 0:
            for q in cutlass.range_constexpr(na):
                red[((jw - 1) * na + q) * 32 + lane] = acc[q]
        cute.arch.sync_threads()
        if jw == 0:
            for jj in cutlass.range_constexpr(self.J - 1):
                for q in cutlass.range_constexpr(na):
                    acc[q] = acc[q] + red[(jj * na + q) * 32 + lane]
            odd = (g % 2).to(o_m008_I32)
            for j in cutlass.range_constexpr(NG):
                for h in cutlass.range_constexpr(2):
                    ob = j * 4 + 2 * h
                    mine, other = acc[ob], acc[ob + 1]
                    if odd == 1:
                        mine, other = acc[ob + 1], acc[ob]
                    got = cute.arch.shuffle_sync_bfly(other, 4)
                    tok = 8 * j + 2 * tq + odd
                    row = 16 * t + 8 * h + g - odd
                    lo, hi = mine, got
                    if odd == 1:
                        lo, hi = got, mine
                    if tok < self.m:
                        o_m008_st2(y.iterator.toint() + o_m008_I64((tok * self.n + row) * 2), lo, hi)


def o_m008_pack(w):
    n, k = w.shape
    T, S = n // 16, k // 32
    lanes = w.view(T, 2, 8, S, 4, 8).permute(0, 3, 2, 4, 1, 5).reshape(T, S, 32, 16)
    bits = lanes.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    hist = torch.bincount(e71.flatten(), minlength=128)
    base = int(torch.stack([hist[i:i + 8].sum() for i in range(121)]).argmax())
    o = (e71 - base).clamp(0, 7)
    esc = (e71 < base) | (e71 > base + 7)
    codes = torch.cat([(o[..., G:G + 4] | (sign[..., G + 4:G + 8] << 3) | (o[..., [G + 5, G + 6, G + 7, G + 4]] << 4)
                        | (sign[..., G:G + 4] << 7)) for G in (0, 8)], dim=-1).to(torch.uint8)
    units = torch.cat([low.to(torch.uint8).reshape(T, S, 512), codes.reshape(T, S, 256)], dim=-1)
    ti, ji, li, ii = esc.nonzero(as_tuple=True)
    cnt = torch.bincount(ti, minlength=T)
    if ti.numel() and int(cnt.max()) > 32:
        return None
    dec16 = ((((sign << 7) | (base + o)) << 8) | low)[ti, ji, li, ii]
    pos = (1 << 31) | ((ji // o_m008_KW) << 16) | (li << 7) | ((ji % o_m008_KW) << 4) | ii
    val = bits[ti, ji, li, ii].to(torch.int64) | ((dec16 ^ 0x8000).to(torch.int64) << 16)
    order = torch.argsort(ti * 64 + ji // o_m008_KW)
    ti, pos, val = ti[order], pos[order], val[order]
    slot = torch.arange(ti.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[ti]
    tab = torch.zeros(T, 32, 2, dtype=torch.int64, device=w.device)
    tab[ti, slot, 0] = pos.to(torch.int64)
    tab[ti, slot, 1] = val
    tab = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32)
    out = torch.cat([tab.view(torch.uint8).view(T, 256), units.reshape(T, S * 768)], dim=1).contiguous()
    return out.view(-1), base * 0x01010101


def o_m008_f12_args(m, n, k):
    def fake(dtype, shape):
        stride = tuple(int(torch.tensor(shape[i + 1:]).prod()) for i in range(len(shape)))
        return cute.runtime.make_fake_tensor(dtype, tuple(shape), stride=stride, assumed_align=16)
    return (fake(cutlass.Uint8, (n // 16 * (256 + k // 32 * 768),)), fake(cutlass.BFloat16, (m, k)),
            fake(cutlass.BFloat16, (m, n)), cutlass.Uint32(0), cuda.CUstream(0))


def build_o_m008(weight, m=None, n=None, k=None):
    m = 8 if m is None else int(m)
    n = 8192 if n is None else int(n)
    k = 1024 if k is None else int(k)
    if m < 1 or m > 8 or n < 16 or n > weight.shape[0] or n % 16 or k < 32 * o_m008_KW or k > weight.shape[1] or \
            k % (32 * o_m008_KW) or (k // (32 * o_m008_KW)) > 32:
        raise ValueError('invalid o m <= 8 dimensions')
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError('O weights must be CUDA BF16')
    p = o_m008_pack(weight[:n, :k].contiguous())
    if p is None:
        return o_m008_build_bf16(weight, m, n, k)
    wb, base4 = p
    fn = cute.compile(o_m008_F12(m, n, k), *o_m008_f12_args(m, n, k))
    cwb, b4 = from_dlpack(wb, assumed_align=16), cutlass.Uint32(base4)

    def runner(x):
        if x.shape != (m, k) or x.dtype != torch.bfloat16 or x.device != wb.device:
            raise ValueError('O input shape/dtype/device mismatch')
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        fn(cwb, from_dlpack(x.contiguous(), assumed_align=16), from_dlpack(out, assumed_align=16), b4,
           cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return out
    runner.keep = wb
    return runner


from typing import Optional, Tuple, Type

class o_m128_PersistentGemm:

    def __init__(self, acc_dtype: type[cutlass.Numeric], tile_shape_mn: tuple[int, int], cluster_shape_mn: tuple[int, int], swizzle_size: int, raster_along_m: bool):
        self.acc_dtype = acc_dtype
        self.cluster_shape_mn = cluster_shape_mn
        self.swizzle_size = swizzle_size
        self.raster_along_m = raster_along_m
        self.mma_inst_shape_mn = None
        self.tile_shape_mnk = (*tile_shape_mn, 1)
        self.atom_layout_mnk = (2, 1, 1) if self.tile_shape_mnk[0] > 64 and self.tile_shape_mnk[1] > 128 else (1, 1, 1)
        self.num_mcast_ctas_a = None
        self.num_mcast_ctas_b = None
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.tiled_mma = None
        self.occupancy = 1
        self.num_dma_warp_groups = 1
        self.num_mma_warp_groups = math.prod(self.atom_layout_mnk)
        self.num_warps_per_warp_group = 4
        self.num_threads_per_warp_group = self.num_warps_per_warp_group * 32
        self.threads_per_cta = (self.num_dma_warp_groups + self.num_mma_warp_groups) * self.num_threads_per_warp_group
        self.load_warp_id = 0
        self.epi_store_warp_id = self.num_dma_warp_groups * self.num_warps_per_warp_group
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.smem_capacity = utils.get_smem_capacity_in_bytes('sm_90')
        self.ab_stage = None
        self.epi_stage = None
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.epi_smem_layout_staged = None
        self.epi_tile = None
        self.shared_storage = None
        self.buffer_align_bytes = 1024
        self.num_mma_threads = self.num_mma_warp_groups * self.num_threads_per_warp_group
        self.epilog_sync_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.num_mma_threads)

    def _setup_attributes(self):
        if self.tile_shape_mnk[0] not in [64, 128]:
            raise ValueError('CTA tile shape M must be 64/128')
        if self.tile_shape_mnk[1] not in [64, 128, 256]:
            raise ValueError('CTA tile shape N must be 64/128/256')
        self.tiled_mma = sm90_utils.make_trivial_tiled_mma(self.a_dtype, self.b_dtype, self.a_layout.sm90_mma_major_mode(), self.b_layout.sm90_mma_major_mode(), self.acc_dtype, self.atom_layout_mnk, tiler_mn=(64, self.tile_shape_mnk[1]))
        mma_inst_shape_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 8
        self.tile_shape_mnk = (self.tile_shape_mnk[0], self.tile_shape_mnk[1], mma_inst_shape_k * mma_inst_tile_k)
        self.cta_layout_mnk = cute.make_layout((*self.cluster_shape_mn, 1))
        self.num_mcast_ctas_a = self.cluster_shape_mn[1]
        self.num_mcast_ctas_b = self.cluster_shape_mn[0]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        is_cooperative = self.atom_layout_mnk == (2, 1, 1)
        self.epi_tile = self._sm90_compute_tile_shape_or_override(self.tile_shape_mnk, self.c_dtype, is_cooperative=is_cooperative)
        self.ab_stage, self.epi_stage = self._compute_stages(self.tile_shape_mnk, self.a_dtype, self.b_dtype, self.epi_tile, self.c_dtype, self.smem_capacity, self.occupancy)
        self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged = self._make_smem_layouts(self.tile_shape_mnk, self.epi_tile, self.a_dtype, self.a_layout, self.b_dtype, self.b_layout, self.ab_stage, self.c_dtype, self.c_layout, self.epi_stage)

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, max_active_clusters: cutlass.Constexpr, stream: cuda.CUstream):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.a_layout = utils.LayoutEnum.from_tensor(a)
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self.c_layout = utils.LayoutEnum.from_tensor(c)
        if cutlass.const_expr(self.a_dtype.width == 16 and self.a_dtype != self.b_dtype):
            raise TypeError(f'Type mismatch: {self.a_dtype} != {self.b_dtype}')
        if cutlass.const_expr(self.a_dtype.width != self.b_dtype.width):
            raise TypeError(f'Type width mismatch: {self.a_dtype.width} != {self.b_dtype.width}')
        if cutlass.const_expr(self.a_dtype.width != 16 and self.a_dtype.width != 8):
            raise TypeError('a_dtype should be float16, float8, or int8 ')
        self._setup_attributes()
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(a, self.a_smem_layout_staged, (self.tile_shape_mnk[0], self.tile_shape_mnk[2]), self.cluster_shape_mn[1])
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(b, self.b_smem_layout_staged, (self.tile_shape_mnk[1], self.tile_shape_mnk[2]), self.cluster_shape_mn[0])
        tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(c, self.epi_smem_layout_staged, self.epi_tile)
        tile_sched_params, grid = self._compute_grid(c, self.tile_shape_mnk, self.cluster_shape_mn, self.swizzle_size, self.raster_along_m, max_active_clusters)

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes]
            sC: cute.struct.Align[cute.struct.MemRange[self.c_dtype, cute.cosize(self.epi_smem_layout_staged)], self.buffer_align_bytes]
        self.shared_storage = SharedStorage
        self.kernel(tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_c, tma_tensor_c, self.tiled_mma, self.cta_layout_mnk, self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged, tile_sched_params).launch(grid=grid, block=[self.threads_per_cta, 1, 1], cluster=(*self.cluster_shape_mn, 1), min_blocks_per_mp=1, stream=stream)
        return

    @cute.kernel
    def kernel(self, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor, tma_atom_c: cute.CopyAtom, mC_mnl: cute.Tensor, tiled_mma: cute.TiledMma, cta_layout_mnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout, epi_smem_layout_staged: cute.ComposedLayout, tile_sched_params: utils.PersistentTileSchedulerParams):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_c)
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)
        a_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=1)
        b_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=0)
        a_mcast_mask = a_mcast_mask if self.is_a_mcast else 0
        b_mcast_mask = b_mcast_mask if self.is_b_mcast else 0
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        tma_copy_bytes = cute.size_in_bytes(self.a_dtype, a_smem_layout) + cute.size_in_bytes(self.b_dtype, b_smem_layout)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()
        mainloop_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        consumer_arrive_cnt = mcast_size * self.num_mma_warp_groups * self.num_warps_per_warp_group
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_arrive_cnt)
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(barrier_storage=mainloop_pipeline_array_ptr, num_stages=self.ab_stage, producer_group=mainloop_pipeline_producer_group, consumer_group=mainloop_pipeline_consumer_group, tx_count=tma_copy_bytes, cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)), defer_sync=True)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sC = storage.sC.get_tensor(epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner)
        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.tile_shape_mnk, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.tile_shape_mnk, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.tile_shape_mnk, (None, None, 0)), (None, None, None))
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        a_cta_crd = cluster_coord_mnk[1]
        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(tma_atom_a, a_cta_crd, a_cta_layout, cute.group_modes(sA, 0, 2), cute.group_modes(gA_mkl, 0, 2))
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(tma_atom_b, b_cta_crd, b_cta_layout, cute.group_modes(sB, 0, 2), cute.group_modes(gB_nkl, 0, 2))
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        mma_warp_group_thread_layout = cute.make_layout(self.num_mma_warp_groups, stride=self.num_threads_per_warp_group)
        thr_mma = tiled_mma.get_slice(mma_warp_group_thread_layout(warp_group_idx - self.num_dma_warp_groups))
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        tCgC = thr_mma.partition_C(gC_mnl)
        acc_shape = tCgC.shape[:3]
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        k_tile_cnt = cute.size(gA_mkl, mode=[3])
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        is_dma_warp_group = warp_group_idx < self.num_dma_warp_groups
        if is_dma_warp_group:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
        if warp_idx == self.load_warp_id:
            tile_sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
            work_tile = tile_sched.initial_work_tile_info()
            mainloop_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                tAgA_mkl = tAgA[None, tile_coord_mnl[0], None, tile_coord_mnl[2]]
                tBgB_nkl = tBgB[None, tile_coord_mnl[1], None, tile_coord_mnl[2]]
                mainloop_producer_state.reset_count()
                for k_tile in range(k_tile_cnt):
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)
                    tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                    tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                    tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                    tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                    cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                    cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                    mainloop_pipeline.producer_commit(mainloop_producer_state)
                    mainloop_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            mainloop_pipeline.producer_tail(mainloop_producer_state)
        if not is_dma_warp_group:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)
            tile_sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
            work_tile = tile_sched.initial_work_tile_info()
            mainloop_consumer_read_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
            mainloop_consumer_release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
            num_k_blocks = cute.size(tCrA, mode=[2])
            copy_atom_r2s = sm90_utils.sm90_get_smem_store_op(self.c_layout, elem_ty_d=self.c_dtype, elem_ty_acc=self.acc_dtype)
            copy_atom_C = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 4), self.c_dtype)
            tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
            tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
            thr_copy_r2s = tiled_copy_r2s.get_slice(tidx - self.num_dma_warp_groups * self.num_threads_per_warp_group)
            tRS_sD = thr_copy_r2s.partition_D(sC)
            tRS_rAcc = tiled_copy_r2s.retile(accumulators)
            rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
            tRS_rD_layout = cute.make_layout(rD_shape[:3])
            tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, self.acc_dtype)
            tRS_rD_out = cute.make_rmem_tensor(tRS_rD_layout.shape, self.c_dtype)
            size_tRS_rD = cute.size(tRS_rD)
            k_pipe_mmas = 1
            prologue_mma_cnt = min(k_pipe_mmas, k_tile_cnt)
            tma_store_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_mma_threads)
            tma_store_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.epi_stage, producer_group=tma_store_producer_group)
            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                gC_mnl_slice = gC_mnl[None, None, *tile_coord_mnl]
                mainloop_consumer_read_state.reset_count()
                mainloop_consumer_release_state.reset_count()
                accumulators.fill(0.0)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                cute.nvgpu.warpgroup.fence()
                for k_tile in range(prologue_mma_cnt):
                    mainloop_pipeline.consumer_wait(mainloop_consumer_read_state)
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                        cute.gemm(tiled_mma, accumulators, tCrA[k_block_coord], tCrB[k_block_coord], accumulators)
                    cute.nvgpu.warpgroup.commit_group()
                    mainloop_consumer_read_state.advance()
                for k_tile in range(prologue_mma_cnt, k_tile_cnt):
                    mainloop_pipeline.consumer_wait(mainloop_consumer_read_state)
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                        cute.gemm(tiled_mma, accumulators, tCrA[k_block_coord], tCrB[k_block_coord], accumulators)
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)
                    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
                    mainloop_consumer_release_state.advance()
                    mainloop_consumer_read_state.advance()
                cute.nvgpu.warpgroup.wait_group(0)
                for k_tile in range(prologue_mma_cnt):
                    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
                    mainloop_consumer_release_state.advance()
                tCgC_for_tma_partition = cute.zipped_divide(gC_mnl_slice, self.epi_tile)
                bSG_sD, bSG_gD = cute.nvgpu.cpasync.tma_partition(tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), tCgC_for_tma_partition)
                epi_tile_num = cute.size(tCgC_for_tma_partition, mode=[1])
                epi_tile_shape = tCgC_for_tma_partition.shape[1]
                epi_tile_layout = cute.make_layout(epi_tile_shape, stride=(epi_tile_shape[1], 1))
                num_prev_epi_tiles = tile_sched.num_tiles_executed * epi_tile_num
                for epi_idx in cutlass.range_constexpr(epi_tile_num):
                    for epi_v in cutlass.range_constexpr(size_tRS_rD):
                        tRS_rD[epi_v] = tRS_rAcc[epi_idx * size_tRS_rD + epi_v]
                    acc_vec = tRS_rD.load()
                    tRS_rD_out.store(acc_vec.to(self.c_dtype))
                    epi_buffer = (num_prev_epi_tiles + epi_idx) % cute.size(tRS_sD, mode=[3])
                    cute.copy(tiled_copy_r2s, tRS_rD_out, tRS_sD[None, None, None, epi_buffer])
                    cute.arch.fence_proxy('async.shared', space='cta')
                    self.epilog_sync_barrier.arrive_and_wait()
                    gmem_coord = epi_tile_layout.get_hier_coord(epi_idx)
                    if warp_idx == self.epi_store_warp_id:
                        cute.copy(tma_atom_c, bSG_sD[None, epi_buffer], bSG_gD[None, gmem_coord])
                        tma_store_pipeline.producer_commit()
                        tma_store_pipeline.producer_acquire()
                    self.epilog_sync_barrier.arrive_and_wait()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            tma_store_pipeline.producer_tail()

    @staticmethod
    def _compute_stages(tile_shape_mnk: tuple[int, int, int], a_dtype: type[cutlass.Numeric], b_dtype: type[cutlass.Numeric], epi_tile: tuple[int, int], c_dtype: type[cutlass.Numeric], smem_capacity: int, occupancy: int) -> tuple[int, int]:
        a_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        b_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        ab_bytes_per_stage = cute.size(a_shape) * a_dtype.width // 8 + cute.size(b_shape) * b_dtype.width // 8
        c_bytes_per_stage = cute.size(epi_tile) * c_dtype.width // 8
        epi_stage = 4
        epi_bytes = c_bytes_per_stage * epi_stage
        mbar_helpers_bytes = 1024
        ab_stage = (smem_capacity // occupancy - (mbar_helpers_bytes + epi_bytes)) // ab_bytes_per_stage
        return (min(ab_stage, 4), epi_stage)

    @staticmethod
    def _sm90_compute_tile_shape_or_override(tile_shape_mnk: tuple[int, int, int], element_type: type[cutlass.Numeric], is_cooperative: bool=False, epi_tile_override: Optional[tuple[int, int]]=None) -> tuple[int, int]:
        if epi_tile_override is not None:
            return epi_tile_override
        if is_cooperative:
            tile_m = min(128, cute.size(tile_shape_mnk, mode=[0]))
            tile_n = min(32, cute.size(tile_shape_mnk, mode=[1]))
            return (tile_m, tile_n)
        else:
            n_perf = 64 if element_type.width == 8 else 32
            tile_m = min(64, cute.size(tile_shape_mnk, mode=[0]))
            tile_n = min(n_perf, cute.size(tile_shape_mnk, mode=[1]))
            return (tile_m, tile_n)

    @staticmethod
    def _make_smem_layouts(tile_shape_mnk: tuple[int, int, int], epi_tile: tuple[int, int], a_dtype: type[cutlass.Numeric], a_layout: utils.LayoutEnum, b_dtype: type[cutlass.Numeric], b_layout: utils.LayoutEnum, ab_stage: int, c_dtype: type[cutlass.Numeric], c_layout: utils.LayoutEnum, epi_stage: int) -> tuple[cute.ComposedLayout, cute.ComposedLayout, cute.ComposedLayout]:
        a_smem_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        a_is_k_major = a_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
        b_is_k_major = b_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
        a_major_mode_size = tile_shape_mnk[2 if a_is_k_major else 0]
        a_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(a_layout, a_dtype, a_major_mode_size), a_dtype)
        a_smem_layout_staged = cute.tile_to_shape(a_smem_layout_atom, cute.append(a_smem_shape, ab_stage), order=(0, 1, 2) if a_is_k_major else (1, 0, 2))
        b_smem_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        b_major_mode_size = tile_shape_mnk[2 if b_is_k_major else 1]
        b_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(b_layout, b_dtype, b_major_mode_size), b_dtype)
        b_smem_layout_staged = cute.tile_to_shape(b_smem_layout_atom, cute.append(b_smem_shape, ab_stage), order=(0, 1, 2) if b_is_k_major else (1, 0, 2))
        c_smem_shape = epi_tile
        c_major_mode_size = epi_tile[1] if c_layout.is_n_major_c() else epi_tile[0]
        c_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(c_layout, c_dtype, c_major_mode_size), c_dtype)
        epi_smem_layout_staged = cute.tile_to_shape(c_smem_layout_atom, cute.append(c_smem_shape, epi_stage), order=(1, 0, 2) if c_layout.is_m_major_c() else (0, 1, 2))
        return (a_smem_layout_staged, b_smem_layout_staged, epi_smem_layout_staged)

    @staticmethod
    def _compute_grid(c: cute.Tensor, tile_shape_mnk: tuple[int, int, int], cluster_shape_mn: tuple[int, int], swizzle_size: int, raster_along_m: bool, max_active_clusters: cutlass.Constexpr) -> tuple[int, int, int]:
        c_shape = cute.slice_(tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[0, (None, None, None)].shape
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        tile_sched_params = utils.PersistentTileSchedulerParams(num_ctas_mnl, cluster_shape_mnl, swizzle_size, raster_along_m)
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)
        return (tile_sched_params, grid)

    @staticmethod
    def _make_tma_store_atoms_and_tensors(tensor_c: cute.Tensor, epi_smem_layout_staged: cute.ComposedLayout, epi_tile: tuple[int, int]) -> tuple[cute.CopyAtom, cute.Tensor]:
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cute.nvgpu.cpasync.make_tiled_tma_atom(cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(), tensor_c, epi_smem_layout, epi_tile)
        return (tma_atom_c, tma_tensor_c)

    @staticmethod
    def _make_tma_atoms_and_tensors(tensor: cute.Tensor, smem_layout_staged: cute.ComposedLayout, smem_tile: tuple[int, int], mcast_dim: int) -> tuple[cute.CopyAtom, cute.Tensor]:
        op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp() if mcast_dim == 1 else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        tma_atom, tma_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(op, tensor, smem_layout, smem_tile, num_multicast=mcast_dim)
        return (tma_atom, tma_tensor)

    @staticmethod
    def is_valid_dtypes(a_dtype: Type[cutlass.Numeric], b_dtype: Type[cutlass.Numeric], acc_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], a_major: str, b_major: str) -> bool:
        is_valid = True
        valid_ab_dtypes = {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.Uint8, cutlass.Int8}
        if a_dtype not in valid_ab_dtypes:
            is_valid = False
        if b_dtype not in valid_ab_dtypes:
            is_valid = False
        if a_dtype.width == 16 and a_dtype != b_dtype:
            is_valid = False
        if a_dtype.width != b_dtype.width:
            is_valid = False
        if not a_dtype.is_same_kind(b_dtype):
            is_valid = False
        if a_dtype.width == 8 and a_major != 'k' or (b_dtype.width == 8 and b_major != 'k'):
            is_valid = False
        acc_ab_compatibility = {cutlass.Float32: {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Uint8, cutlass.Int8}}
        if a_dtype not in acc_ab_compatibility[acc_dtype]:
            is_valid = False
        acc_c_compatibility = {cutlass.Float32: {cutlass.Float32, cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float32, cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Float32, cutlass.Float16, cutlass.Int32, cutlass.Int8, cutlass.Uint8}}
        if c_dtype not in acc_c_compatibility[acc_dtype]:
            is_valid = False
        return is_valid

    @staticmethod
    def is_valid_tensor_alignment(m: int, n: int, k: int, l: int, ab_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], a_major: str, b_major: str, c_major: str) -> bool:
        is_valid = True

        def check_contigous_16B_alignment(dtype, is_mode0_major, tensor_shape):
            major_mode_idx = 0 if is_mode0_major else 1
            num_major_elements = tensor_shape[major_mode_idx]
            num_contiguous_elements = 16 * 8 // dtype.width
            return num_major_elements % num_contiguous_elements == 0
        if not check_contigous_16B_alignment(ab_dtype, a_major == 'm', (m, k, l)) or not check_contigous_16B_alignment(ab_dtype, b_major == 'n', (n, k, l)) or (not check_contigous_16B_alignment(c_dtype, c_major == 'm', (m, n, l))):
            is_valid = False
        return is_valid

@cute.kernel
def o_m128_reduce_kernel(partials: cute.Tensor, output: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    index = bidx * 128 + tidx
    if index < cute.size(output):
        value = cutlass.Float32(0.0)
        for split in cutlass.range(cute.size(partials, mode=[0]), unroll_full=True):
            value += partials[split, index]
        output[index] = value.to(cutlass.BFloat16)

@cute.jit
def o_m128_reduce_launch(partials: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
    o_m128_reduce_kernel(partials, output).launch(grid=((cute.size(output) + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream)

def build_o_m128(weight, m=None, n=None, k=None):
    m = 128 if m is None else int(m)
    n = 8192 if n is None else int(n)
    k = 1024 if k is None else int(k)
    if m < 1 or n < 1 or n > weight.shape[0] or (k != weight.shape[1]):
        raise ValueError('invalid projection dimensions')
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise TypeError('this projection requires CUDA BF16 weights')
    if n % 8 or k % 8:
        raise ValueError('TMA contiguous dimensions must be aligned to 16 bytes')
    split = 1 if k % (1 * 8) == 0 else 1
    kp = k // split
    row_major_output = m % 8 == 0
    prepared_weight = weight[:n].contiguous()
    weight_3d = prepared_weight.as_strided((n, kp, split), (k, 1, kp))
    cute_weight = from_dlpack(weight_3d, assumed_align=16)
    synthetic_x = torch.zeros((m, k), device=weight.device, dtype=torch.bfloat16)
    synthetic_partial = torch.empty((split, n, m) if row_major_output else (split, m, n), device=weight.device, dtype=torch.float32 if split > 1 else torch.bfloat16)
    synthetic_out = torch.empty((m, n), device=weight.device, dtype=torch.bfloat16)
    cx = from_dlpack(synthetic_x.as_strided((m, kp, split), (k, 1, kp)), assumed_align=16)
    cp = from_dlpack(synthetic_partial.permute(1, 2, 0) if row_major_output else synthetic_partial.permute(2, 1, 0), assumed_align=16)
    gemm = o_m128_PersistentGemm(cutlass.Float32, (64, 128), (1, 1), 1, True)
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    max_active_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(1) * 1
    compiled = cute.compile(gemm, cute_weight, cx, cp, max_active_clusters, stream)
    compiled(cute_weight, cx, cp, stream)
    reduce_compiled = None
    if split > 1:
        reduce_compiled = cute.compile(o_m128_reduce_launch, from_dlpack(synthetic_partial.view(split, m * n), assumed_align=16), from_dlpack(synthetic_out.view(-1), assumed_align=16), stream)
        reduce_compiled(from_dlpack(synthetic_partial.view(split, m * n), assumed_align=16), from_dlpack(synthetic_out.view(-1), assumed_align=16), stream)

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared_weight.device:
            raise ValueError('input does not match this prepared projection')
        x = x.contiguous()
        cx = from_dlpack(x.as_strided((m, kp, split), (k, 1, kp)), assumed_align=16)
        partial = torch.empty((split, n, m) if row_major_output else (split, m, n), device=x.device, dtype=torch.float32 if split > 1 else torch.bfloat16)
        cp = from_dlpack(partial.permute(1, 2, 0) if row_major_output else partial.permute(2, 1, 0), assumed_align=16)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        compiled(cute_weight, cx, cp, stream)
        if split == 1:
            return partial[0].T if row_major_output else partial[0]
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        reduce_compiled(from_dlpack(partial.view(split, m * n), assumed_align=16), from_dlpack(out.view(-1), assumed_align=16), stream)
        return out
    runner.tuning = {'tile': (64, 128), 'cluster': (1, 1), 'stage_cap': 4, 'swap': True, 'split': split, 'ab_stage': gemm.ab_stage, 'epi_stage': gemm.epi_stage}
    return runner



class o_m256_PersistentGemm:

    def __init__(self, acc_dtype: type[cutlass.Numeric], tile_shape_mn: tuple[int, int], cluster_shape_mn: tuple[int, int], swizzle_size: int, raster_along_m: bool):
        self.acc_dtype = acc_dtype
        self.cluster_shape_mn = cluster_shape_mn
        self.swizzle_size = swizzle_size
        self.raster_along_m = raster_along_m
        self.mma_inst_shape_mn = None
        self.tile_shape_mnk = (*tile_shape_mn, 1)
        self.atom_layout_mnk = (2, 1, 1) if self.tile_shape_mnk[0] > 64 and self.tile_shape_mnk[1] > 128 else (1, 1, 1)
        self.num_mcast_ctas_a = None
        self.num_mcast_ctas_b = None
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.tiled_mma = None
        self.occupancy = 1
        self.num_dma_warp_groups = 1
        self.num_mma_warp_groups = math.prod(self.atom_layout_mnk)
        self.num_warps_per_warp_group = 4
        self.num_threads_per_warp_group = self.num_warps_per_warp_group * 32
        self.threads_per_cta = (self.num_dma_warp_groups + self.num_mma_warp_groups) * self.num_threads_per_warp_group
        self.load_warp_id = 0
        self.epi_store_warp_id = self.num_dma_warp_groups * self.num_warps_per_warp_group
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.smem_capacity = utils.get_smem_capacity_in_bytes('sm_90')
        self.ab_stage = None
        self.epi_stage = None
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.epi_smem_layout_staged = None
        self.epi_tile = None
        self.shared_storage = None
        self.buffer_align_bytes = 1024
        self.num_mma_threads = self.num_mma_warp_groups * self.num_threads_per_warp_group
        self.epilog_sync_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.num_mma_threads)

    def _setup_attributes(self):
        if self.tile_shape_mnk[0] not in [64, 128]:
            raise ValueError('CTA tile shape M must be 64/128')
        if self.tile_shape_mnk[1] not in [64, 128, 256]:
            raise ValueError('CTA tile shape N must be 64/128/256')
        self.tiled_mma = sm90_utils.make_trivial_tiled_mma(self.a_dtype, self.b_dtype, self.a_layout.sm90_mma_major_mode(), self.b_layout.sm90_mma_major_mode(), self.acc_dtype, self.atom_layout_mnk, tiler_mn=(64, self.tile_shape_mnk[1]))
        mma_inst_shape_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.tile_shape_mnk = (self.tile_shape_mnk[0], self.tile_shape_mnk[1], mma_inst_shape_k * mma_inst_tile_k)
        self.cta_layout_mnk = cute.make_layout((*self.cluster_shape_mn, 1))
        self.num_mcast_ctas_a = self.cluster_shape_mn[1]
        self.num_mcast_ctas_b = self.cluster_shape_mn[0]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        is_cooperative = self.atom_layout_mnk == (2, 1, 1)
        self.epi_tile = self._sm90_compute_tile_shape_or_override(self.tile_shape_mnk, self.c_dtype, is_cooperative=is_cooperative)
        self.ab_stage, self.epi_stage = self._compute_stages(self.tile_shape_mnk, self.a_dtype, self.b_dtype, self.epi_tile, self.c_dtype, self.smem_capacity, self.occupancy)
        self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged = self._make_smem_layouts(self.tile_shape_mnk, self.epi_tile, self.a_dtype, self.a_layout, self.b_dtype, self.b_layout, self.ab_stage, self.c_dtype, self.c_layout, self.epi_stage)

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, max_active_clusters: cutlass.Constexpr, stream: cuda.CUstream):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.a_layout = utils.LayoutEnum.from_tensor(a)
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self.c_layout = utils.LayoutEnum.from_tensor(c)
        if cutlass.const_expr(self.a_dtype.width == 16 and self.a_dtype != self.b_dtype):
            raise TypeError(f'Type mismatch: {self.a_dtype} != {self.b_dtype}')
        if cutlass.const_expr(self.a_dtype.width != self.b_dtype.width):
            raise TypeError(f'Type width mismatch: {self.a_dtype.width} != {self.b_dtype.width}')
        if cutlass.const_expr(self.a_dtype.width != 16 and self.a_dtype.width != 8):
            raise TypeError('a_dtype should be float16, float8, or int8 ')
        self._setup_attributes()
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(a, self.a_smem_layout_staged, (self.tile_shape_mnk[0], self.tile_shape_mnk[2]), self.cluster_shape_mn[1])
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(b, self.b_smem_layout_staged, (self.tile_shape_mnk[1], self.tile_shape_mnk[2]), self.cluster_shape_mn[0])
        tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(c, self.epi_smem_layout_staged, self.epi_tile)
        tile_sched_params, grid = self._compute_grid(c, self.tile_shape_mnk, self.cluster_shape_mn, self.swizzle_size, self.raster_along_m, max_active_clusters)

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes]
            sC: cute.struct.Align[cute.struct.MemRange[self.c_dtype, cute.cosize(self.epi_smem_layout_staged)], self.buffer_align_bytes]
        self.shared_storage = SharedStorage
        self.kernel(tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_c, tma_tensor_c, self.tiled_mma, self.cta_layout_mnk, self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged, tile_sched_params).launch(grid=grid, block=[self.threads_per_cta, 1, 1], cluster=(*self.cluster_shape_mn, 1), min_blocks_per_mp=1, stream=stream)
        return

    @cute.kernel
    def kernel(self, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor, tma_atom_c: cute.CopyAtom, mC_mnl: cute.Tensor, tiled_mma: cute.TiledMma, cta_layout_mnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout, epi_smem_layout_staged: cute.ComposedLayout, tile_sched_params: utils.PersistentTileSchedulerParams):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_c)
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)
        a_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=1)
        b_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=0)
        a_mcast_mask = a_mcast_mask if self.is_a_mcast else 0
        b_mcast_mask = b_mcast_mask if self.is_b_mcast else 0
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        tma_copy_bytes = cute.size_in_bytes(self.a_dtype, a_smem_layout) + cute.size_in_bytes(self.b_dtype, b_smem_layout)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()
        mainloop_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        consumer_arrive_cnt = mcast_size * self.num_mma_warp_groups * self.num_warps_per_warp_group
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_arrive_cnt)
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(barrier_storage=mainloop_pipeline_array_ptr, num_stages=self.ab_stage, producer_group=mainloop_pipeline_producer_group, consumer_group=mainloop_pipeline_consumer_group, tx_count=tma_copy_bytes, cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)), defer_sync=True)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sC = storage.sC.get_tensor(epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner)
        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.tile_shape_mnk, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.tile_shape_mnk, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.tile_shape_mnk, (None, None, 0)), (None, None, None))
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        a_cta_crd = cluster_coord_mnk[1]
        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(tma_atom_a, a_cta_crd, a_cta_layout, cute.group_modes(sA, 0, 2), cute.group_modes(gA_mkl, 0, 2))
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(tma_atom_b, b_cta_crd, b_cta_layout, cute.group_modes(sB, 0, 2), cute.group_modes(gB_nkl, 0, 2))
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        mma_warp_group_thread_layout = cute.make_layout(self.num_mma_warp_groups, stride=self.num_threads_per_warp_group)
        thr_mma = tiled_mma.get_slice(mma_warp_group_thread_layout(warp_group_idx - self.num_dma_warp_groups))
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        tCgC = thr_mma.partition_C(gC_mnl)
        acc_shape = tCgC.shape[:3]
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        k_tile_cnt = cute.size(gA_mkl, mode=[3])
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        is_dma_warp_group = warp_group_idx < self.num_dma_warp_groups
        if is_dma_warp_group:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
        if warp_idx == self.load_warp_id:
            tile_sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
            work_tile = tile_sched.initial_work_tile_info()
            mainloop_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                tAgA_mkl = tAgA[None, tile_coord_mnl[0], None, tile_coord_mnl[2]]
                tBgB_nkl = tBgB[None, tile_coord_mnl[1], None, tile_coord_mnl[2]]
                mainloop_producer_state.reset_count()
                for k_tile in range(k_tile_cnt):
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)
                    tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                    tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                    tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                    tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                    cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                    cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                    mainloop_pipeline.producer_commit(mainloop_producer_state)
                    mainloop_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            mainloop_pipeline.producer_tail(mainloop_producer_state)
        if not is_dma_warp_group:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)
            tile_sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
            work_tile = tile_sched.initial_work_tile_info()
            mainloop_consumer_read_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
            mainloop_consumer_release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
            num_k_blocks = cute.size(tCrA, mode=[2])
            copy_atom_r2s = sm90_utils.sm90_get_smem_store_op(self.c_layout, elem_ty_d=self.c_dtype, elem_ty_acc=self.acc_dtype)
            copy_atom_C = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 4), self.c_dtype)
            tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
            tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
            thr_copy_r2s = tiled_copy_r2s.get_slice(tidx - self.num_dma_warp_groups * self.num_threads_per_warp_group)
            tRS_sD = thr_copy_r2s.partition_D(sC)
            tRS_rAcc = tiled_copy_r2s.retile(accumulators)
            rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
            tRS_rD_layout = cute.make_layout(rD_shape[:3])
            tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, self.acc_dtype)
            tRS_rD_out = cute.make_rmem_tensor(tRS_rD_layout.shape, self.c_dtype)
            size_tRS_rD = cute.size(tRS_rD)
            k_pipe_mmas = 1
            prologue_mma_cnt = min(k_pipe_mmas, k_tile_cnt)
            tma_store_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_mma_threads)
            tma_store_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.epi_stage, producer_group=tma_store_producer_group)
            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                gC_mnl_slice = gC_mnl[None, None, *tile_coord_mnl]
                mainloop_consumer_read_state.reset_count()
                mainloop_consumer_release_state.reset_count()
                accumulators.fill(0.0)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                cute.nvgpu.warpgroup.fence()
                for k_tile in range(prologue_mma_cnt):
                    mainloop_pipeline.consumer_wait(mainloop_consumer_read_state)
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                        cute.gemm(tiled_mma, accumulators, tCrA[k_block_coord], tCrB[k_block_coord], accumulators)
                    cute.nvgpu.warpgroup.commit_group()
                    mainloop_consumer_read_state.advance()
                for k_tile in range(prologue_mma_cnt, k_tile_cnt):
                    mainloop_pipeline.consumer_wait(mainloop_consumer_read_state)
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                        cute.gemm(tiled_mma, accumulators, tCrA[k_block_coord], tCrB[k_block_coord], accumulators)
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)
                    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
                    mainloop_consumer_release_state.advance()
                    mainloop_consumer_read_state.advance()
                cute.nvgpu.warpgroup.wait_group(0)
                for k_tile in range(prologue_mma_cnt):
                    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
                    mainloop_consumer_release_state.advance()
                tCgC_for_tma_partition = cute.zipped_divide(gC_mnl_slice, self.epi_tile)
                bSG_sD, bSG_gD = cute.nvgpu.cpasync.tma_partition(tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), tCgC_for_tma_partition)
                epi_tile_num = cute.size(tCgC_for_tma_partition, mode=[1])
                epi_tile_shape = tCgC_for_tma_partition.shape[1]
                epi_tile_layout = cute.make_layout(epi_tile_shape, stride=(epi_tile_shape[1], 1))
                num_prev_epi_tiles = tile_sched.num_tiles_executed * epi_tile_num
                for epi_idx in cutlass.range_constexpr(epi_tile_num):
                    for epi_v in cutlass.range_constexpr(size_tRS_rD):
                        tRS_rD[epi_v] = tRS_rAcc[epi_idx * size_tRS_rD + epi_v]
                    acc_vec = tRS_rD.load()
                    tRS_rD_out.store(acc_vec.to(self.c_dtype))
                    epi_buffer = (num_prev_epi_tiles + epi_idx) % cute.size(tRS_sD, mode=[3])
                    cute.copy(tiled_copy_r2s, tRS_rD_out, tRS_sD[None, None, None, epi_buffer])
                    cute.arch.fence_proxy('async.shared', space='cta')
                    self.epilog_sync_barrier.arrive_and_wait()
                    gmem_coord = epi_tile_layout.get_hier_coord(epi_idx)
                    if warp_idx == self.epi_store_warp_id:
                        cute.copy(tma_atom_c, bSG_sD[None, epi_buffer], bSG_gD[None, gmem_coord])
                        tma_store_pipeline.producer_commit()
                        tma_store_pipeline.producer_acquire()
                    self.epilog_sync_barrier.arrive_and_wait()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            tma_store_pipeline.producer_tail()

    @staticmethod
    def _compute_stages(tile_shape_mnk: tuple[int, int, int], a_dtype: type[cutlass.Numeric], b_dtype: type[cutlass.Numeric], epi_tile: tuple[int, int], c_dtype: type[cutlass.Numeric], smem_capacity: int, occupancy: int) -> tuple[int, int]:
        a_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        b_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        ab_bytes_per_stage = cute.size(a_shape) * a_dtype.width // 8 + cute.size(b_shape) * b_dtype.width // 8
        c_bytes_per_stage = cute.size(epi_tile) * c_dtype.width // 8
        epi_stage = 4
        epi_bytes = c_bytes_per_stage * epi_stage
        mbar_helpers_bytes = 1024
        ab_stage = (smem_capacity // occupancy - (mbar_helpers_bytes + epi_bytes)) // ab_bytes_per_stage
        return (min(ab_stage, 5), epi_stage)

    @staticmethod
    def _sm90_compute_tile_shape_or_override(tile_shape_mnk: tuple[int, int, int], element_type: type[cutlass.Numeric], is_cooperative: bool=False, epi_tile_override: Optional[tuple[int, int]]=None) -> tuple[int, int]:
        if epi_tile_override is not None:
            return epi_tile_override
        if is_cooperative:
            tile_m = min(128, cute.size(tile_shape_mnk, mode=[0]))
            tile_n = min(32, cute.size(tile_shape_mnk, mode=[1]))
            return (tile_m, tile_n)
        else:
            n_perf = 64 if element_type.width == 8 else 32
            tile_m = min(64, cute.size(tile_shape_mnk, mode=[0]))
            tile_n = min(n_perf, cute.size(tile_shape_mnk, mode=[1]))
            return (tile_m, tile_n)

    @staticmethod
    def _make_smem_layouts(tile_shape_mnk: tuple[int, int, int], epi_tile: tuple[int, int], a_dtype: type[cutlass.Numeric], a_layout: utils.LayoutEnum, b_dtype: type[cutlass.Numeric], b_layout: utils.LayoutEnum, ab_stage: int, c_dtype: type[cutlass.Numeric], c_layout: utils.LayoutEnum, epi_stage: int) -> tuple[cute.ComposedLayout, cute.ComposedLayout, cute.ComposedLayout]:
        a_smem_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        a_is_k_major = a_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
        b_is_k_major = b_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
        a_major_mode_size = tile_shape_mnk[2 if a_is_k_major else 0]
        a_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(a_layout, a_dtype, a_major_mode_size), a_dtype)
        a_smem_layout_staged = cute.tile_to_shape(a_smem_layout_atom, cute.append(a_smem_shape, ab_stage), order=(0, 1, 2) if a_is_k_major else (1, 0, 2))
        b_smem_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        b_major_mode_size = tile_shape_mnk[2 if b_is_k_major else 1]
        b_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(b_layout, b_dtype, b_major_mode_size), b_dtype)
        b_smem_layout_staged = cute.tile_to_shape(b_smem_layout_atom, cute.append(b_smem_shape, ab_stage), order=(0, 1, 2) if b_is_k_major else (1, 0, 2))
        c_smem_shape = epi_tile
        c_major_mode_size = epi_tile[1] if c_layout.is_n_major_c() else epi_tile[0]
        c_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(c_layout, c_dtype, c_major_mode_size), c_dtype)
        epi_smem_layout_staged = cute.tile_to_shape(c_smem_layout_atom, cute.append(c_smem_shape, epi_stage), order=(1, 0, 2) if c_layout.is_m_major_c() else (0, 1, 2))
        return (a_smem_layout_staged, b_smem_layout_staged, epi_smem_layout_staged)

    @staticmethod
    def _compute_grid(c: cute.Tensor, tile_shape_mnk: tuple[int, int, int], cluster_shape_mn: tuple[int, int], swizzle_size: int, raster_along_m: bool, max_active_clusters: cutlass.Constexpr) -> tuple[int, int, int]:
        c_shape = cute.slice_(tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[0, (None, None, None)].shape
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        tile_sched_params = utils.PersistentTileSchedulerParams(num_ctas_mnl, cluster_shape_mnl, swizzle_size, raster_along_m)
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)
        return (tile_sched_params, grid)

    @staticmethod
    def _make_tma_store_atoms_and_tensors(tensor_c: cute.Tensor, epi_smem_layout_staged: cute.ComposedLayout, epi_tile: tuple[int, int]) -> tuple[cute.CopyAtom, cute.Tensor]:
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cute.nvgpu.cpasync.make_tiled_tma_atom(cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(), tensor_c, epi_smem_layout, epi_tile)
        return (tma_atom_c, tma_tensor_c)

    @staticmethod
    def _make_tma_atoms_and_tensors(tensor: cute.Tensor, smem_layout_staged: cute.ComposedLayout, smem_tile: tuple[int, int], mcast_dim: int) -> tuple[cute.CopyAtom, cute.Tensor]:
        op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp() if mcast_dim == 1 else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        tma_atom, tma_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(op, tensor, smem_layout, smem_tile, num_multicast=mcast_dim)
        return (tma_atom, tma_tensor)

    @staticmethod
    def is_valid_dtypes(a_dtype: Type[cutlass.Numeric], b_dtype: Type[cutlass.Numeric], acc_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], a_major: str, b_major: str) -> bool:
        is_valid = True
        valid_ab_dtypes = {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.Uint8, cutlass.Int8}
        if a_dtype not in valid_ab_dtypes:
            is_valid = False
        if b_dtype not in valid_ab_dtypes:
            is_valid = False
        if a_dtype.width == 16 and a_dtype != b_dtype:
            is_valid = False
        if a_dtype.width != b_dtype.width:
            is_valid = False
        if not a_dtype.is_same_kind(b_dtype):
            is_valid = False
        if a_dtype.width == 8 and a_major != 'k' or (b_dtype.width == 8 and b_major != 'k'):
            is_valid = False
        acc_ab_compatibility = {cutlass.Float32: {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Uint8, cutlass.Int8}}
        if a_dtype not in acc_ab_compatibility[acc_dtype]:
            is_valid = False
        acc_c_compatibility = {cutlass.Float32: {cutlass.Float32, cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float32, cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Float32, cutlass.Float16, cutlass.Int32, cutlass.Int8, cutlass.Uint8}}
        if c_dtype not in acc_c_compatibility[acc_dtype]:
            is_valid = False
        return is_valid

    @staticmethod
    def is_valid_tensor_alignment(m: int, n: int, k: int, l: int, ab_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], a_major: str, b_major: str, c_major: str) -> bool:
        is_valid = True

        def check_contigous_16B_alignment(dtype, is_mode0_major, tensor_shape):
            major_mode_idx = 0 if is_mode0_major else 1
            num_major_elements = tensor_shape[major_mode_idx]
            num_contiguous_elements = 16 * 8 // dtype.width
            return num_major_elements % num_contiguous_elements == 0
        if not check_contigous_16B_alignment(ab_dtype, a_major == 'm', (m, k, l)) or not check_contigous_16B_alignment(ab_dtype, b_major == 'n', (n, k, l)) or (not check_contigous_16B_alignment(c_dtype, c_major == 'm', (m, n, l))):
            is_valid = False
        return is_valid

@cute.kernel
def o_m256_reduce_kernel(partials: cute.Tensor, output: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    index = bidx * 128 + tidx
    if index < cute.size(output):
        value = cutlass.Float32(0.0)
        for split in cutlass.range(cute.size(partials, mode=[0]), unroll_full=True):
            value += partials[split, index]
        output[index] = value.to(cutlass.BFloat16)

@cute.jit
def o_m256_reduce_launch(partials: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
    o_m256_reduce_kernel(partials, output).launch(grid=((cute.size(output) + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream)

def build_o_m256(weight, m=None, n=None, k=None):
    m = 256 if m is None else int(m)
    n = 8192 if n is None else int(n)
    k = 1024 if k is None else int(k)
    if m < 1 or n < 1 or n > weight.shape[0] or (k != weight.shape[1]):
        raise ValueError('invalid projection dimensions')
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise TypeError('this projection requires CUDA BF16 weights')
    if n % 8 or k % 8:
        raise ValueError('TMA contiguous dimensions must be aligned to 16 bytes')
    split = 1 if k % (1 * 8) == 0 else 1
    kp = k // split
    prepared_weight = weight[:n].contiguous()
    weight_3d = prepared_weight.as_strided((n, kp, split), (k, 1, kp))
    cute_weight = from_dlpack(weight_3d, assumed_align=16)
    synthetic_x = torch.zeros((m, k), device=weight.device, dtype=torch.bfloat16)
    synthetic_partial = torch.empty((split, m, n), device=weight.device, dtype=torch.float32 if split > 1 else torch.bfloat16)
    synthetic_out = torch.empty((m, n), device=weight.device, dtype=torch.bfloat16)
    cx = from_dlpack(synthetic_x.as_strided((m, kp, split), (k, 1, kp)), assumed_align=16)
    cp = from_dlpack(synthetic_partial.permute(2, 1, 0), assumed_align=16)
    gemm = o_m256_PersistentGemm(cutlass.Float32, (64, 256), (1, 1), 1, True)
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    max_active_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(1) * 1
    compiled = cute.compile(gemm, cute_weight, cx, cp, max_active_clusters, stream)
    compiled(cute_weight, cx, cp, stream)
    reduce_compiled = None
    if split > 1:
        reduce_compiled = cute.compile(o_m256_reduce_launch, from_dlpack(synthetic_partial.view(split, m * n), assumed_align=16), from_dlpack(synthetic_out.view(-1), assumed_align=16), stream)
        reduce_compiled(from_dlpack(synthetic_partial.view(split, m * n), assumed_align=16), from_dlpack(synthetic_out.view(-1), assumed_align=16), stream)

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared_weight.device:
            raise ValueError('input does not match this prepared projection')
        x = x.contiguous()
        cx = from_dlpack(x.as_strided((m, kp, split), (k, 1, kp)), assumed_align=16)
        partial = torch.empty((split, m, n), device=x.device, dtype=torch.float32 if split > 1 else torch.bfloat16)
        cp = from_dlpack(partial.permute(2, 1, 0), assumed_align=16)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        compiled(cute_weight, cx, cp, stream)
        if split == 1:
            return partial[0]
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        reduce_compiled(from_dlpack(partial.view(split, m * n), assumed_align=16), from_dlpack(out.view(-1), assumed_align=16), stream)
        return out
    runner.tuning = {'tile': (64, 256), 'cluster': (1, 1), 'stage_cap': 5, 'swap': True, 'split': split, 'ab_stage': gemm.ab_stage, 'epi_stage': gemm.epi_stage}
    return runner




'CPU template; pooler_m128 is replaced separately in each independently editable case.'
from cutlass.base_dsl import dsl_user_op as pooler_m128_dsl_user_op
from cutlass._mlir import ir as pooler_m128_ir
from cutlass._mlir.dialects import llvm as pooler_m128_llvm


from cutlass._mlir.dialects import nvvm as pooler_m128_nvvm
from cutlass.cute.nvgpu import cpasync as pooler_m128_cpasync
import cutlass.utils.hopper_helpers as pooler_m128_hopper

@pooler_m128_dsl_user_op
def pooler_m128_shared4(ptr, *, loc=None, ip=None):
    result = pooler_m128_llvm.inline_asm(pooler_m128_ir.Type.parse('!llvm.struct<(i32,i32,i32,i32)>'), [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)], 'ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,r', has_side_effects=True, loc=loc, ip=ip)
    return tuple((cutlass.Uint32(pooler_m128_llvm.extractvalue(cutlass.Uint32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4)))

@pooler_m128_dsl_user_op
def pooler_m128_perm(a, b, selector, *, loc=None, ip=None):
    return cutlass.Uint32(pooler_m128_llvm.inline_asm(cutlass.Uint32.mlir_type, [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in (a, b, selector)], 'prmt.b32 $0,$1,$2,$3;', '=r,r,r,r', loc=loc, ip=ip))

@pooler_m128_dsl_user_op
def pooler_m128_bcast(v, *, loc=None, ip=None):
    return cutlass.Int32(pooler_m128_llvm.bitcast(cutlass.Int32.mlir_type, v.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))

@pooler_m128_dsl_user_op
def pooler_m128_bulk(dst, src, bar, bytes, *, loc=None, ip=None):
    pooler_m128_nvvm.cp_async_bulk_shared_cluster_global(dst.to_llvm_ptr(loc=loc, ip=ip), src.to_llvm_ptr(loc=loc, ip=ip), bar.to_llvm_ptr(loc=loc, ip=ip), cutlass.Int32(bytes).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)

@pooler_m128_dsl_user_op
def pooler_m128_named_barrier(bar, count, *, loc=None, ip=None):
    pooler_m128_nvvm.barrier(barrier_id=cutlass.Int32(bar).ir_value(loc=loc, ip=ip), number_of_threads=cutlass.Int32(count).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)

@pooler_m128_dsl_user_op
def pooler_m128_wgmma(a0, a1, a2, a3, desc, acc, *, loc=None, ip=None):
    nr = len(acc)
    bn = nr * 2
    ins = [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3)]
    ins.append(cutlass.Uint64(desc).ir_value(loc=loc, ip=ip))
    ins += [v.ir_value(loc=loc, ip=ip) for v in acc]
    dst = '{' + ','.join(('$' + str(i) for i in range(nr))) + '}'
    a = '{' + ','.join(('$' + str(nr + i) for i in range(4))) + '}'
    asm = 'wgmma.mma_async.sync.aligned.m64n' + str(bn) + 'k16.f32.bf16.bf16 ' + dst + ', ' + a + ', $' + str(nr + 4) + ', 1, 1, 1, 0;'
    constraints = ','.join(['=f'] * nr + ['r'] * 4 + ['l'] + [str(i) for i in range(nr)])
    result = pooler_m128_llvm.inline_asm(pooler_m128_ir.Type.parse('!llvm.struct<(' + ','.join(['f32'] * nr) + ')>'), ins, asm, constraints, has_side_effects=True, loc=loc, ip=ip)
    return tuple((cutlass.Float32(pooler_m128_llvm.extractvalue(cutlass.Float32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(nr)))

@pooler_m128_dsl_user_op
def pooler_m128_keep(v, *, loc=None, ip=None):
    typ = type(v)
    return typ(pooler_m128_llvm.inline_asm(typ.mlir_type, [v.ir_value(loc=loc, ip=ip)], '', '=f,0' if typ == cutlass.Float32 else '=r,0', has_side_effects=True, loc=loc, ip=ip))

@pooler_m128_dsl_user_op
def pooler_m128_wait_cluster(ptr, phase, *, loc=None, ip=None):
    pooler_m128_llvm.inline_asm(None, [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip), cutlass.Uint32(phase).ir_value(loc=loc, ip=ip)], '{ .reg .pred p; WAIT${:uid}: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT${:uid}; }', 'r,r,~{memory}', has_side_effects=True, loc=loc, ip=ip)

@pooler_m128_dsl_user_op
def pooler_m128_shared1(ptr, *, loc=None, ip=None):
    return cutlass.Uint32(pooler_m128_llvm.inline_asm(cutlass.Uint32.mlir_type, [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)], 'ld.shared.b32 $0, [$1];', '=r,r', has_side_effects=True, loc=loc, ip=ip))

@pooler_m128_dsl_user_op
def pooler_m128_vector_copy(src, dst, *, loc=None, ip=None):
    pooler_m128_llvm.inline_asm(None, [src.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip), dst.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)], '{ .reg .b32 a,b,c,d; ld.shared.v4.b32 {a,b,c,d}, [$0]; st.global.v4.b32 [$1], {a,b,c,d}; }', 'r,l,~{memory}', has_side_effects=True, loc=loc, ip=ip)

class pooler_m128_compressed:

    def __init__(self, m, n, k, bn, cs, kc, cwg, sp, codec):
        self.m, self.n, self.k = (m, n, k)
        self.bn, self.cs, self.kc, self.cwg, self.sp = (bn, cs, kc, cwg, sp)
        self.codec = codec
        self.cb = kc * 8192
        self.xb = kc * bn * 128
        self.slot = self.cb + self.xb
        self.ring = cs * self.slot
        self.outbytes = (bn * 144 + 1023) // 1024 * 1024
        self.redbytes = (cwg - 1) * 128 * (bn // 2) * 4
        self.own = (4 + sp - 1) // sp
        self.recvbytes = (sp - 1) * self.own * 16 * bn * 4
        self.work = max(self.ring, self.outbytes + self.redbytes)
        self.bars = self.work + self.recvbytes
        self.sizes = self.bars + (2 * cs + 1) * 8
        self.soff = self.sizes + (cs * kc * 4 + 7) // 8 * 8
        self.smem = self.soff + ((k // 64 + 1) * 4 + 7) // 8 * 8

    @cute.jit
    def __call__(self, w: cute.Tensor, off: cute.Tensor, x: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        sl = cute.tile_to_shape(pooler_m128_hopper.make_smem_layout_atom(pooler_m128_hopper.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR, cutlass.BFloat16, 64), cutlass.BFloat16), (self.bn, 64), (0, 1))
        atom, tx = pooler_m128_cpasync.make_tiled_tma_atom(pooler_m128_cpasync.CopyBulkTensorTileG2SOp(), x, sl, (self.bn, 64))
        self.kernel(w, off, atom, tx, sl, y).launch(grid=(self.n // 64, 1, self.sp), block=(128 * self.cwg + 32, 1, 1), cluster=(1, 1, self.sp), smem=self.smem, min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def decode(self, p, size, frag, t):
        l = t % 32
        r0 = t // 32 * 16 + l // 4
        if size == 8192:
            for j in cutlass.range_constexpr(4):
                v = pooler_m128_shared4(p + t * 64 + 16 * j)
                for q in cutlass.range_constexpr(4):
                    frag[4 * j + q] = v[q]
        else:
            b = cute.make_tensor(p, cute.make_layout(8192))
            h0 = b[r0].to(cutlass.Uint32)
            h1 = b[r0 + 8].to(cutlass.Uint32)
            s0 = pooler_m128_shared4(p + 64 + t * 16)
            s1 = pooler_m128_shared4(p + 64 + 2048 + t * 16)
            ns = pooler_m128_shared4(p + 4160 + t * 16)
            base = pooler_m128_perm(h0, h1, 17408)
            ss = (s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3])
            for s in cutlass.range_constexpr(4):
                for half in cutlass.range_constexpr(2):
                    sb = ss[2 * s + half]
                    nib = ns[s] >> 4 * half
                    if cutlass.const_expr(self.codec == 0):
                        e = base - (nib & cutlass.Uint32(252645135))
                        lo = cute.arch.lop3(e << 7, sb, cutlass.Uint32(2155905152), 228)
                        hi = cute.arch.lop3(sb, e >> 1, cutlass.Uint32(2155905152), 228)
                    else:
                        e = base - (nib & cutlass.Uint32(117901063))
                        lo = sb
                        hi = cute.arch.lop3(nib << 4, e, cutlass.Uint32(2155905152), 228)
                    frag[4 * s + 2 * half] = pooler_m128_perm(lo, hi, 20800)
                    frag[4 * s + 2 * half + 1] = pooler_m128_perm(lo, hi, 29538)
            if size != 6208:
                raw = cute.make_tensor(cute.recast_ptr(p, dtype=cutlass.Uint32), cute.make_layout(2048))
                if h0 >= 192:
                    idx = 1552 + (h0 - 192) * 32 + l % 4
                    for s in cutlass.range_constexpr(4):
                        frag[4 * s] = pooler_m128_shared1(p + 4 * (idx + 8 * s))
                        frag[4 * s + 2] = pooler_m128_shared1(p + 4 * (idx + 8 * s + 4))
                if h1 >= 192:
                    idx = 1552 + (h1 - 192) * 32 + l % 4
                    for s in cutlass.range_constexpr(4):
                        frag[4 * s + 1] = pooler_m128_shared1(p + 4 * (idx + 8 * s))
                        frag[4 * s + 3] = pooler_m128_shared1(p + 4 * (idx + 8 * s + 4))

    @cute.jit
    def stage(self, i, ns, t, sm, sz, bars, frag, acc):
        s = i % self.cs
        for a in cutlass.range_constexpr(1):
            for q in cutlass.range_constexpr(self.bn // 2):
                acc[q, a] = pooler_m128_keep(acc[q, a])
        cute.nvgpu.warpgroup.wait_group(0)
        for a in cutlass.range_constexpr(1):
            for q in cutlass.range_constexpr(self.bn // 2):
                acc[q, a] = pooler_m128_keep(acc[q, a])
        if i >= self.cwg and t == 0 and (i - self.cwg + self.cs < ns):
            cute.arch.mbarrier_arrive(bars.iterator + self.cs + (i - self.cwg) % self.cs)
        cute.arch.mbarrier_wait(bars.iterator + s, i // self.cs & 1)
        p = sm.iterator + s * self.slot
        co = cutlass.Int32(0)
        for j in cutlass.range_constexpr(self.kc):
            size = sz[s * self.kc + j]
            self.decode(p + co, size, frag[None, j], t)
            co += size
        for j in cutlass.range_constexpr(self.kc):
            for q in cutlass.range_constexpr(16):
                frag[q, j] = pooler_m128_keep(frag[q, j])
        cute.nvgpu.warpgroup.fence()
        for j in cutlass.range_constexpr(self.kc):
            a = (p + self.cb + j * self.bn * 128).toint().to(cutlass.Uint64)
            desc = (a & 262143) >> 4 | cutlass.Uint64(1) << 16 | cutlass.Uint64(64) << 32 | cutlass.Uint64(1) << 62
            for kk in cutlass.range_constexpr(4):
                ai = 0
                v = pooler_m128_wgmma(frag[4 * kk, j], frag[4 * kk + 1, j], frag[4 * kk + 2, j], frag[4 * kk + 3, j], desc + 2 * kk, tuple((acc[q, ai] for q in range(self.bn // 2))))
                for q in cutlass.range_constexpr(self.bn // 2):
                    acc[q, ai] = v[q]
        cute.nvgpu.warpgroup.commit_group()
        for a in cutlass.range_constexpr(1):
            for q in cutlass.range_constexpr(self.bn // 2):
                acc[q, a] = pooler_m128_keep(acc[q, a])

    @cute.kernel
    def kernel(self, w: cute.Tensor, off: cute.Tensor, atom: cute.CopyAtom, tx: cute.Tensor, sl: cute.ComposedLayout, y: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        rt, _, ks = cute.arch.block_idx()
        kt = self.k // 64
        nsa = kt // self.kc
        st0 = ks * nsa // self.sp
        ns = (ks + 1) * nsa // self.sp - st0
        sm = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024), cute.make_layout(self.smem))
        bars = cute.make_tensor(cute.recast_ptr(sm.iterator + self.bars, dtype=cutlass.Uint64), cute.make_layout(2 * self.cs + 1))
        sz = cute.make_tensor(cute.recast_ptr(sm.iterator + self.sizes, dtype=cutlass.Int32), cute.make_layout(self.cs * self.kc))
        soff = cute.make_tensor(cute.recast_ptr(sm.iterator + self.soff, dtype=cutlass.Int32), cute.make_layout(kt + 1))
        if tid == 0:
            for s in cutlass.range_constexpr(self.cs):
                cute.arch.mbarrier_init(bars.iterator + s, 1)
                cute.arch.mbarrier_init(bars.iterator + self.cs + s, 1)
            if cutlass.const_expr(self.sp > 1):
                own = (4 + self.sp - 1 - ks) // self.sp
                cute.arch.mbarrier_init(bars.iterator + 2 * self.cs, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator + 2 * self.cs, (self.sp - 1) * own * 16 * self.bn * 4)
            cute.arch.mbarrier_init_fence()
        for e in range(tid, ns * self.kc + 1, 128 * self.cwg + 32):
            soff[e] = off[rt * kt + st0 * self.kc + e]
        cute.arch.sync_threads()
        if cutlass.const_expr(self.sp > 1):
            cute.arch.cluster_arrive_relaxed()
        if tid >= 128 * self.cwg:
            gx = cute.local_tile(tx, (self.bn, 64), (0, None))
            for i in range(ns):
                s = i % self.cs
                if i >= self.cs:
                    cute.arch.mbarrier_wait(bars.iterator + self.cs + s, i // self.cs - 1 & 1)
                p = sm.iterator + s * self.slot
                o0 = soff[i * self.kc]
                nb = soff[i * self.kc + self.kc] - o0
                if tid == 128 * self.cwg:
                    for j in cutlass.range_constexpr(self.kc):
                        sz[s * self.kc + j] = soff[i * self.kc + j + 1] - soff[i * self.kc + j]
                    cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator + s, nb + self.xb)
                    pooler_m128_bulk(p, w.iterator + o0, bars.iterator + s, nb)
                for j in cutlass.range_constexpr(self.kc):
                    sx = cute.make_tensor(cute.recast_ptr(p + self.cb + j * self.bn * 128, sl.inner, dtype=cutlass.BFloat16), sl.outer)
                    ts, tg = pooler_m128_cpasync.tma_partition(atom, 0, cute.make_layout(1), cute.group_modes(sx, 0, 2), cute.group_modes(gx, 0, 2))
                    cute.copy(atom, tg[None, (st0 + i) * self.kc + j], ts, tma_bar_ptr=bars.iterator + s)
        else:
            g = tid // 128
            t = tid % 128
            acc = cute.make_rmem_tensor(cute.make_layout((self.bn // 2, 1), stride=(1, self.bn // 2)), cutlass.Float32)
            acc.fill(0.0)
            frag0 = cute.make_rmem_tensor(cute.make_layout((16, self.kc), stride=(1, 16)), cutlass.Uint32)
            frag0.fill(0)
            for i in range(g, ns, self.cwg):
                self.stage(i, ns, t, sm, sz, bars, frag0, acc)
            cute.nvgpu.warpgroup.wait_group(0)
            for q in cutlass.range_constexpr(self.bn // 2):
                acc[q, 0] = pooler_m128_keep(acc[q, 0])
            if cutlass.const_expr(self.cwg > 1):
                pooler_m128_named_barrier(2, 128 * self.cwg)
            red = cute.make_tensor(cute.recast_ptr(sm.iterator + self.outbytes, dtype=cutlass.Float32), cute.make_layout(max(1, self.redbytes // 4)))
            if cutlass.const_expr(self.cwg > 1):
                if g > 0:
                    for q in cutlass.range_constexpr(self.bn // 2):
                        red[((g - 1) * (self.bn // 2) + q) * 128 + t] = acc[q, 0]
                pooler_m128_named_barrier(2, 128 * self.cwg)
            if g == 0:
                for p in cutlass.range_constexpr(self.cwg - 1):
                    for q in cutlass.range_constexpr(self.bn // 2):
                        acc[q, 0] += red[(p * (self.bn // 2) + q) * 128 + t]
                warp = t // 32
                lane = t % 32
                owner = warp % self.sp
                if cutlass.const_expr(self.sp > 1):
                    cute.arch.cluster_wait()
                    recv = cute.make_tensor(cute.recast_ptr(sm.iterator + self.work, dtype=cutlass.Float32), cute.make_layout(self.recvbytes // 4))
                    if owner != ks:
                        slot = (ks - (ks > owner).to(cutlass.Int32)) * self.own + warp // self.sp
                        for j4 in cutlass.range_constexpr(self.bn // 8):
                            idx = slot * 16 * self.bn + lane * 4 + j4 * 128
                            vals = tuple((pooler_m128_bcast(acc[4 * j4 + r, 0]) for r in range(4)))
                            cute.arch.store_async_dsmem(recv.iterator + cute.assume(idx, divby=4), vals, bars.iterator + 2 * self.cs, owner)
                    pooler_m128_wait_cluster(bars.iterator + 2 * self.cs, 0)
                    if owner == ks:
                        for p in cutlass.range_constexpr(self.sp - 1):
                            for j4 in cutlass.range_constexpr(self.bn // 8):
                                idx = (p * self.own + warp // self.sp) * 16 * self.bn + lane * 4 + j4 * 128
                                for r in cutlass.range_constexpr(4):
                                    acc[4 * j4 + r, 0] += recv[idx + r]
                ost = cute.make_tensor(cute.recast_ptr(sm.iterator, dtype=cutlass.BFloat16), cute.make_layout(self.outbytes // 2))
                for j in cutlass.range_constexpr(self.bn // 8):
                    for q in cutlass.range_constexpr(4):
                        tok = 8 * j + 2 * (lane % 4) + q % 2
                        col = 16 * warp + lane // 4 + 8 * (q // 2)
                        ost[tok * 72 + col] = acc[4 * j + q, 0].to(cutlass.BFloat16)
                pooler_m128_named_barrier(1, 128)
                for e in range(t, self.bn * 8, 128):
                    tok = e // 8
                    ch = e % 8
                    if tok < self.m and (self.sp == 1 or ch // 2 % self.sp == ks):
                        src = cute.make_tensor(ost.iterator + tok * 72 + ch * 8, cute.make_layout(8))
                        dst = cute.make_tensor(y.iterator + tok * self.n + rt * 64 + ch * 8, cute.make_layout(8))
                        pooler_m128_vector_copy(src.iterator, dst.iterator)

def pooler_m128_bkp_frag_index(device):
    t = torch.arange(128, device=device)[:, None]
    j = torch.arange(32, device=device)[None, :]
    w, l = (t // 32, t % 32)
    s, a, p = (j // 8, j // 2 % 4, j % 2)
    return (16 * w + l // 4 + 8 * (a & 1)) * 64 + 16 * s + 2 * (l % 4) + p + 8 * (a >> 1)

def pooler_m128_bkp_encode(w: torch.Tensor):
    n, k = w.shape
    nb = n // 64 * (k // 64)
    dev = w.device
    u = (w.contiguous().view(torch.int16).to(torch.int32) & 65535).view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3)
    u = u.reshape(nb, 64, 64)
    e = u >> 8 & 127
    base = e.amax(-1)
    row_raw = base - e.amin(-1) > 7
    nraw = row_raw.sum(-1)
    box_raw = nraw >= 16
    size = torch.where(box_raw, 8192, 6208 + 128 * nraw).to(torch.int64)
    off = torch.zeros(nb + 1, dtype=torch.int64, device=dev)
    off[1:] = torch.cumsum(size, 0)
    ridx = torch.cumsum(row_raw.to(torch.int32), -1) - row_raw.to(torch.int32)
    hdr = torch.where(row_raw, 192 + ridx, base)
    keep = (~row_raw)[:, :, None]
    fi = pooler_m128_bkp_frag_index(dev).reshape(-1)
    sm = torch.where(keep, u & 255, 0).view(nb, 4096)[:, fi]
    d = torch.where(keep, base[:, :, None] - e | u >> 15 << 3, 0).view(nb, 4096)[:, fi].view(nb, 512, 8)
    nib = d[..., :4] | d[..., 4:] << 4
    t = torch.zeros((nb, 8192), dtype=torch.uint8, device=dev)
    t[:, :64] = hdr.to(torch.uint8)
    t[:, 64:4160] = sm.view(nb, 128, 2, 16).permute(0, 2, 1, 3).reshape(nb, 4096).to(torch.uint8)
    t[:, 4160:6208] = nib.to(torch.uint8).view(nb, 2048)
    img = u.to(torch.int16).contiguous().view(torch.uint8).view(nb, 64, 128)
    sel = row_raw & ~box_raw[:, None]
    if bool(sel.any()):
        b, r = sel.nonzero(as_tuple=True)
        dest = (b * 8192 + 6208 + 128 * ridx[b, r].to(torch.int64))[:, None] + torch.arange(128, device=dev)[None, :]
        t.view(-1)[dest.reshape(-1)] = img[b, r].reshape(-1)
    if bool(box_raw.any()):
        t[box_raw] = u[box_raw].view(-1, 4096)[:, fi].to(torch.int16).contiguous().view(torch.uint8).view(-1, 8192)
    mask = torch.arange(8192, device=dev)[None, :] < size[:, None]
    assert int(off[-1]) < 2 ** 31, 'bkp: int32 box offsets overflow'
    return (t[mask].contiguous(), off.to(torch.int32).contiguous())

pooler_m128_BYTES = 57058928


def build_pooler_m128(weight, m=None, n=None, k=None):
    m = 128 if m is None else int(m)
    n = 4096 if n is None else int(n)
    k = 8192 if k is None else int(k)
    if (m, n, k) != (128, 4096, 8192):
        return None
    if weight.dtype != torch.bfloat16 or not weight.is_cuda or tuple(weight.shape) != (n, k):
        raise ValueError('BKP2 requires the BF16 pooler matrix')
    packed, offsets = pooler_m128_bkp_encode(weight)
    if packed.numel() > 0.85 * weight.numel() * 2:
        return None
    packed = torch.cat([packed, packed.new_zeros(pooler_m128_BYTES - packed.numel())])
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    cw = from_dlpack(packed, assumed_align=16)
    co = from_dlpack(offsets, assumed_align=4)
    x = torch.zeros((m, k), device=weight.device, dtype=torch.bfloat16)
    y = torch.empty((m * n,), device=weight.device, dtype=torch.bfloat16)
    op = pooler_m128_compressed(m, n, k, 128, 4, 2, 2, 2, 1)
    fn = cute.compile(op, cw, co, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), stream)
    fn(cw, co, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), stream)

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != packed.device:
            raise ValueError('input does not match prepared projection')
        y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        fn(cw, co, from_dlpack(x.contiguous(), assumed_align=16), from_dlpack(y.view(-1), assumed_align=16), cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner._tuning_resources = {'compressed_bytes': packed.numel(), 'raw_bytes': weight.numel() * 2, 'smem': op.smem}
    return runner




class pooler_m256_PersistentGemm:

    def __init__(self, acc_dtype: type[cutlass.Numeric], tile_shape_mn: tuple[int, int], cluster_shape_mn: tuple[int, int], swizzle_size: int, raster_along_m: bool):
        self.acc_dtype = acc_dtype
        self.cluster_shape_mn = cluster_shape_mn
        self.swizzle_size = swizzle_size
        self.raster_along_m = raster_along_m
        self.mma_inst_shape_mn = None
        self.tile_shape_mnk = (*tile_shape_mn, 1)
        self.atom_layout_mnk = (1, 1, 1)
        self.num_mcast_ctas_a = None
        self.num_mcast_ctas_b = None
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.tiled_mma = None
        self.occupancy = 1
        self.num_dma_warp_groups = 1
        self.num_mma_warp_groups = math.prod(self.atom_layout_mnk)
        self.num_warps_per_warp_group = 4
        self.num_threads_per_warp_group = self.num_warps_per_warp_group * 32
        self.threads_per_cta = (self.num_dma_warp_groups + self.num_mma_warp_groups) * self.num_threads_per_warp_group
        self.load_warp_id = 0
        self.epi_store_warp_id = self.num_dma_warp_groups * self.num_warps_per_warp_group
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.smem_capacity = utils.get_smem_capacity_in_bytes('sm_90')
        self.ab_stage = None
        self.epi_stage = None
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.epi_smem_layout_staged = None
        self.epi_tile = None
        self.shared_storage = None
        self.buffer_align_bytes = 1024
        self.num_mma_threads = self.num_mma_warp_groups * self.num_threads_per_warp_group
        self.epilog_sync_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.num_mma_threads)

    def _setup_attributes(self):
        if self.tile_shape_mnk[0] not in [64, 128]:
            raise ValueError('CTA tile shape M must be 64/128')
        if self.tile_shape_mnk[1] not in [64, 128, 256]:
            raise ValueError('CTA tile shape N must be 64/128/256')
        self.tiled_mma = sm90_utils.make_trivial_tiled_mma(self.a_dtype, self.b_dtype, self.a_layout.sm90_mma_major_mode(), self.b_layout.sm90_mma_major_mode(), self.acc_dtype, self.atom_layout_mnk, tiler_mn=(64, self.tile_shape_mnk[1]))
        mma_inst_shape_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.tile_shape_mnk = (self.tile_shape_mnk[0], self.tile_shape_mnk[1], mma_inst_shape_k * mma_inst_tile_k)
        self.cta_layout_mnk = cute.make_layout((*self.cluster_shape_mn, 1))
        self.num_mcast_ctas_a = self.cluster_shape_mn[1]
        self.num_mcast_ctas_b = self.cluster_shape_mn[0]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        is_cooperative = self.atom_layout_mnk == (2, 1, 1)
        self.epi_tile = self._sm90_compute_tile_shape_or_override(self.tile_shape_mnk, self.c_dtype, is_cooperative=is_cooperative)
        self.ab_stage, self.epi_stage = self._compute_stages(self.tile_shape_mnk, self.a_dtype, self.b_dtype, self.epi_tile, self.c_dtype, self.smem_capacity, self.occupancy)
        self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged = self._make_smem_layouts(self.tile_shape_mnk, self.epi_tile, self.a_dtype, self.a_layout, self.b_dtype, self.b_layout, self.ab_stage, self.c_dtype, self.c_layout, self.epi_stage)
        self.ab_bytes = cute.size_in_bytes(self.a_dtype, self.a_smem_layout_staged) + cute.size_in_bytes(self.b_dtype, self.b_smem_layout_staged)
        self.epi_bytes = cute.size_in_bytes(self.c_dtype, self.epi_smem_layout_staged)
        if self.ab_stage <= 2 or self.ab_bytes + self.epi_bytes + 1024 > self.smem_capacity:
            raise ValueError('unsafe persistent shared-memory/pipeline configuration')

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, max_active_clusters: cutlass.Constexpr, stream: cuda.CUstream):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.a_layout = utils.LayoutEnum.from_tensor(a)
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self.c_layout = utils.LayoutEnum.from_tensor(c)
        if cutlass.const_expr(self.a_dtype.width == 16 and self.a_dtype != self.b_dtype):
            raise TypeError(f'Type mismatch: {self.a_dtype} != {self.b_dtype}')
        if cutlass.const_expr(self.a_dtype.width != self.b_dtype.width):
            raise TypeError(f'Type width mismatch: {self.a_dtype.width} != {self.b_dtype.width}')
        if cutlass.const_expr(self.a_dtype.width != 16 and self.a_dtype.width != 8):
            raise TypeError('a_dtype should be float16, float8, or int8 ')
        self._setup_attributes()
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(a, self.a_smem_layout_staged, (self.tile_shape_mnk[0], self.tile_shape_mnk[2]), self.cluster_shape_mn[1])
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(b, self.b_smem_layout_staged, (self.tile_shape_mnk[1], self.tile_shape_mnk[2]), self.cluster_shape_mn[0])
        tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(c, self.epi_smem_layout_staged, self.epi_tile)
        tile_sched_params, grid = self._compute_grid(c, self.tile_shape_mnk, self.cluster_shape_mn, self.swizzle_size, self.raster_along_m, max_active_clusters)

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes]
            sC: cute.struct.Align[cute.struct.MemRange[self.c_dtype, cute.cosize(self.epi_smem_layout_staged)], self.buffer_align_bytes]
        self.shared_storage = SharedStorage
        self.kernel(tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_c, tma_tensor_c, self.tiled_mma, self.cta_layout_mnk, self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged, tile_sched_params).launch(grid=grid, block=[self.threads_per_cta, 1, 1], cluster=(*self.cluster_shape_mn, 1), min_blocks_per_mp=1, stream=stream)
        return

    @cute.kernel
    def kernel(self, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor, tma_atom_c: cute.CopyAtom, mC_mnl: cute.Tensor, tiled_mma: cute.TiledMma, cta_layout_mnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout, epi_smem_layout_staged: cute.ComposedLayout, tile_sched_params: utils.PersistentTileSchedulerParams):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_c)
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)
        a_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=1)
        b_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=0)
        a_mcast_mask = a_mcast_mask if self.is_a_mcast else 0
        b_mcast_mask = b_mcast_mask if self.is_b_mcast else 0
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        tma_copy_bytes = cute.size_in_bytes(self.a_dtype, a_smem_layout) + cute.size_in_bytes(self.b_dtype, b_smem_layout)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()
        mainloop_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        consumer_arrive_cnt = mcast_size * self.num_mma_warp_groups * self.num_warps_per_warp_group
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_arrive_cnt)
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(barrier_storage=mainloop_pipeline_array_ptr, num_stages=self.ab_stage, producer_group=mainloop_pipeline_producer_group, consumer_group=mainloop_pipeline_consumer_group, tx_count=tma_copy_bytes, cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)), defer_sync=True)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sC = storage.sC.get_tensor(epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner)
        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.tile_shape_mnk, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.tile_shape_mnk, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.tile_shape_mnk, (None, None, 0)), (None, None, None))
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        a_cta_crd = cluster_coord_mnk[1]
        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(tma_atom_a, a_cta_crd, a_cta_layout, cute.group_modes(sA, 0, 2), cute.group_modes(gA_mkl, 0, 2))
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(tma_atom_b, b_cta_crd, b_cta_layout, cute.group_modes(sB, 0, 2), cute.group_modes(gB_nkl, 0, 2))
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        mma_warp_group_thread_layout = cute.make_layout(self.num_mma_warp_groups, stride=self.num_threads_per_warp_group)
        thr_mma = tiled_mma.get_slice(mma_warp_group_thread_layout(warp_group_idx - self.num_dma_warp_groups))
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        tCgC = thr_mma.partition_C(gC_mnl)
        acc_shape = tCgC.shape[:3]
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        k_tile_cnt = cute.size(gA_mkl, mode=[3])
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        is_dma_warp_group = warp_group_idx < self.num_dma_warp_groups
        if is_dma_warp_group:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
        if warp_idx == self.load_warp_id:
            tile_sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
            work_tile = tile_sched.initial_work_tile_info()
            mainloop_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                tAgA_mkl = tAgA[None, tile_coord_mnl[0], None, tile_coord_mnl[2]]
                tBgB_nkl = tBgB[None, tile_coord_mnl[1], None, tile_coord_mnl[2]]
                mainloop_producer_state.reset_count()
                for k_tile in range(k_tile_cnt):
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)
                    tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                    tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                    tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                    tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                    cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                    cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                    mainloop_pipeline.producer_commit(mainloop_producer_state)
                    mainloop_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            mainloop_pipeline.producer_tail(mainloop_producer_state)
        if not is_dma_warp_group:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)
            tile_sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
            work_tile = tile_sched.initial_work_tile_info()
            mainloop_consumer_read_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
            mainloop_consumer_release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
            num_k_blocks = cute.size(tCrA, mode=[2])
            copy_atom_r2s = sm90_utils.sm90_get_smem_store_op(self.c_layout, elem_ty_d=self.c_dtype, elem_ty_acc=self.acc_dtype)
            copy_atom_C = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 4), self.c_dtype)
            tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
            tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
            thr_copy_r2s = tiled_copy_r2s.get_slice(tidx - self.num_dma_warp_groups * self.num_threads_per_warp_group)
            tRS_sD = thr_copy_r2s.partition_D(sC)
            tRS_rAcc = tiled_copy_r2s.retile(accumulators)
            rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
            tRS_rD_layout = cute.make_layout(rD_shape[:3])
            tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, self.acc_dtype)
            tRS_rD_out = cute.make_rmem_tensor(tRS_rD_layout.shape, self.c_dtype)
            size_tRS_rD = cute.size(tRS_rD)
            k_pipe_mmas = 2
            prologue_mma_cnt = min(k_pipe_mmas, k_tile_cnt)
            tma_store_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_mma_threads)
            tma_store_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.epi_stage, producer_group=tma_store_producer_group)
            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                gC_mnl_slice = gC_mnl[None, None, *tile_coord_mnl]
                mainloop_consumer_read_state.reset_count()
                mainloop_consumer_release_state.reset_count()
                accumulators.fill(0.0)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                cute.nvgpu.warpgroup.fence()
                for k_tile in range(prologue_mma_cnt):
                    mainloop_pipeline.consumer_wait(mainloop_consumer_read_state)
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                        cute.gemm(tiled_mma, accumulators, tCrA[k_block_coord], tCrB[k_block_coord], accumulators)
                    cute.nvgpu.warpgroup.commit_group()
                    mainloop_consumer_read_state.advance()
                for k_tile in range(prologue_mma_cnt, k_tile_cnt):
                    mainloop_pipeline.consumer_wait(mainloop_consumer_read_state)
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                        cute.gemm(tiled_mma, accumulators, tCrA[k_block_coord], tCrB[k_block_coord], accumulators)
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)
                    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
                    mainloop_consumer_release_state.advance()
                    mainloop_consumer_read_state.advance()
                cute.nvgpu.warpgroup.wait_group(0)
                for k_tile in range(prologue_mma_cnt):
                    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
                    mainloop_consumer_release_state.advance()
                tCgC_for_tma_partition = cute.zipped_divide(gC_mnl_slice, self.epi_tile)
                bSG_sD, bSG_gD = cute.nvgpu.cpasync.tma_partition(tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), tCgC_for_tma_partition)
                epi_tile_num = cute.size(tCgC_for_tma_partition, mode=[1])
                epi_tile_shape = tCgC_for_tma_partition.shape[1]
                epi_tile_layout = cute.make_layout(epi_tile_shape, stride=(epi_tile_shape[1], 1))
                num_prev_epi_tiles = tile_sched.num_tiles_executed * epi_tile_num
                for epi_idx in cutlass.range_constexpr(epi_tile_num):
                    for epi_v in cutlass.range_constexpr(size_tRS_rD):
                        tRS_rD[epi_v] = tRS_rAcc[epi_idx * size_tRS_rD + epi_v]
                    acc_vec = tRS_rD.load()
                    tRS_rD_out.store(acc_vec.to(self.c_dtype))
                    epi_buffer = (num_prev_epi_tiles + epi_idx) % cute.size(tRS_sD, mode=[3])
                    cute.copy(tiled_copy_r2s, tRS_rD_out, tRS_sD[None, None, None, epi_buffer])
                    cute.arch.fence_proxy('async.shared', space='cta')
                    self.epilog_sync_barrier.arrive_and_wait()
                    gmem_coord = epi_tile_layout.get_hier_coord(epi_idx)
                    if warp_idx == self.epi_store_warp_id:
                        cute.copy(tma_atom_c, bSG_sD[None, epi_buffer], bSG_gD[None, gmem_coord])
                        tma_store_pipeline.producer_commit()
                        tma_store_pipeline.producer_acquire()
                    self.epilog_sync_barrier.arrive_and_wait()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            tma_store_pipeline.producer_tail()

    @staticmethod
    def _compute_stages(tile_shape_mnk: tuple[int, int, int], a_dtype: type[cutlass.Numeric], b_dtype: type[cutlass.Numeric], epi_tile: tuple[int, int], c_dtype: type[cutlass.Numeric], smem_capacity: int, occupancy: int) -> tuple[int, int]:
        a_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        b_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        ab_bytes_per_stage = cute.size(a_shape) * a_dtype.width // 8 + cute.size(b_shape) * b_dtype.width // 8
        c_bytes_per_stage = cute.size(epi_tile) * c_dtype.width // 8
        epi_stage = 2
        epi_bytes = c_bytes_per_stage * epi_stage
        mbar_helpers_bytes = 1024
        ab_stage = (smem_capacity // occupancy - (mbar_helpers_bytes + epi_bytes)) // ab_bytes_per_stage
        return (ab_stage, epi_stage)

    @staticmethod
    def _sm90_compute_tile_shape_or_override(tile_shape_mnk: tuple[int, int, int], element_type: type[cutlass.Numeric], is_cooperative: bool=False, epi_tile_override: Optional[tuple[int, int]]=None) -> tuple[int, int]:
        if epi_tile_override is not None:
            return epi_tile_override
        if is_cooperative:
            tile_m = min(128, cute.size(tile_shape_mnk, mode=[0]))
            tile_n = min(32, cute.size(tile_shape_mnk, mode=[1]))
            return (tile_m, tile_n)
        else:
            n_perf = 64 if element_type.width == 8 else 32
            tile_m = min(64, cute.size(tile_shape_mnk, mode=[0]))
            tile_n = min(n_perf, cute.size(tile_shape_mnk, mode=[1]))
            return (tile_m, tile_n)

    @staticmethod
    def _make_smem_layouts(tile_shape_mnk: tuple[int, int, int], epi_tile: tuple[int, int], a_dtype: type[cutlass.Numeric], a_layout: utils.LayoutEnum, b_dtype: type[cutlass.Numeric], b_layout: utils.LayoutEnum, ab_stage: int, c_dtype: type[cutlass.Numeric], c_layout: utils.LayoutEnum, epi_stage: int) -> tuple[cute.ComposedLayout, cute.ComposedLayout, cute.ComposedLayout]:
        a_smem_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        a_is_k_major = a_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
        b_is_k_major = b_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
        a_major_mode_size = tile_shape_mnk[2 if a_is_k_major else 0]
        a_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(a_layout, a_dtype, a_major_mode_size), a_dtype)
        a_smem_layout_staged = cute.tile_to_shape(a_smem_layout_atom, cute.append(a_smem_shape, ab_stage), order=(0, 1, 2) if a_is_k_major else (1, 0, 2))
        b_smem_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        b_major_mode_size = tile_shape_mnk[2 if b_is_k_major else 1]
        b_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(b_layout, b_dtype, b_major_mode_size), b_dtype)
        b_smem_layout_staged = cute.tile_to_shape(b_smem_layout_atom, cute.append(b_smem_shape, ab_stage), order=(0, 1, 2) if b_is_k_major else (1, 0, 2))
        c_smem_shape = epi_tile
        c_major_mode_size = epi_tile[1] if c_layout.is_n_major_c() else epi_tile[0]
        c_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(c_layout, c_dtype, c_major_mode_size), c_dtype)
        epi_smem_layout_staged = cute.tile_to_shape(c_smem_layout_atom, cute.append(c_smem_shape, epi_stage), order=(1, 0, 2) if c_layout.is_m_major_c() else (0, 1, 2))
        return (a_smem_layout_staged, b_smem_layout_staged, epi_smem_layout_staged)

    @staticmethod
    def _compute_grid(c: cute.Tensor, tile_shape_mnk: tuple[int, int, int], cluster_shape_mn: tuple[int, int], swizzle_size: int, raster_along_m: bool, max_active_clusters: cutlass.Constexpr) -> tuple[int, int, int]:
        c_shape = cute.slice_(tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[0, (None, None, None)].shape
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        tile_sched_params = utils.PersistentTileSchedulerParams(num_ctas_mnl, cluster_shape_mnl, swizzle_size, raster_along_m)
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)
        return (tile_sched_params, grid)

    @staticmethod
    def _make_tma_store_atoms_and_tensors(tensor_c: cute.Tensor, epi_smem_layout_staged: cute.ComposedLayout, epi_tile: tuple[int, int]) -> tuple[cute.CopyAtom, cute.Tensor]:
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cute.nvgpu.cpasync.make_tiled_tma_atom(cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(), tensor_c, epi_smem_layout, epi_tile)
        return (tma_atom_c, tma_tensor_c)

    @staticmethod
    def _make_tma_atoms_and_tensors(tensor: cute.Tensor, smem_layout_staged: cute.ComposedLayout, smem_tile: tuple[int, int], mcast_dim: int) -> tuple[cute.CopyAtom, cute.Tensor]:
        op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp() if mcast_dim == 1 else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        tma_atom, tma_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(op, tensor, smem_layout, smem_tile, num_multicast=mcast_dim)
        return (tma_atom, tma_tensor)

    @staticmethod
    def is_valid_dtypes(a_dtype: Type[cutlass.Numeric], b_dtype: Type[cutlass.Numeric], acc_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], a_major: str, b_major: str) -> bool:
        is_valid = True
        valid_ab_dtypes = {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.Uint8, cutlass.Int8}
        if a_dtype not in valid_ab_dtypes:
            is_valid = False
        if b_dtype not in valid_ab_dtypes:
            is_valid = False
        if a_dtype.width == 16 and a_dtype != b_dtype:
            is_valid = False
        if a_dtype.width != b_dtype.width:
            is_valid = False
        if not a_dtype.is_same_kind(b_dtype):
            is_valid = False
        if a_dtype.width == 8 and a_major != 'k' or (b_dtype.width == 8 and b_major != 'k'):
            is_valid = False
        acc_ab_compatibility = {cutlass.Float32: {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Uint8, cutlass.Int8}}
        if a_dtype not in acc_ab_compatibility[acc_dtype]:
            is_valid = False
        acc_c_compatibility = {cutlass.Float32: {cutlass.Float32, cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float32, cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Float32, cutlass.Float16, cutlass.Int32, cutlass.Int8, cutlass.Uint8}}
        if c_dtype not in acc_c_compatibility[acc_dtype]:
            is_valid = False
        return is_valid

    @staticmethod
    def is_valid_tensor_alignment(m: int, n: int, k: int, l: int, ab_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], a_major: str, b_major: str, c_major: str) -> bool:
        is_valid = True

        def check_contigous_16B_alignment(dtype, is_mode0_major, tensor_shape):
            major_mode_idx = 0 if is_mode0_major else 1
            num_major_elements = tensor_shape[major_mode_idx]
            num_contiguous_elements = 16 * 8 // dtype.width
            return num_major_elements % num_contiguous_elements == 0
        if not check_contigous_16B_alignment(ab_dtype, a_major == 'm', (m, k, l)) or not check_contigous_16B_alignment(ab_dtype, b_major == 'n', (n, k, l)) or (not check_contigous_16B_alignment(c_dtype, c_major == 'm', (m, n, l))):
            is_valid = False
        return is_valid

def build_pooler_m256(weight, m=None, n=None, k=None):
    m = 256 if m is None else int(m)
    n = 4096 if n is None else int(n)
    k = 8192 if k is None else int(k)
    if (m, n, k) != (256, 4096, 8192):
        return None
    if weight.dtype != torch.bfloat16 or not weight.is_cuda or weight.shape != (n, k):
        raise ValueError('prepared weight must be the CUDA BF16 pooler matrix')
    prepared_weight = weight.t().contiguous().t() if True else weight.contiguous()
    cute_weight = from_dlpack(prepared_weight.unsqueeze(0).permute(1, 2, 0), assumed_align=16)
    sx = torch.zeros((1, m, k), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    gm, gn = (n, m) if True else (m, n)
    sc = torch.empty((1, gm, gn), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    cx, cc = (from_dlpack(sx, assumed_align=16), from_dlpack(sc, assumed_align=16))
    a, b = (cute_weight, cx) if True else (cx, cute_weight)
    gemm = pooler_m256_PersistentGemm(cutlass.Float32, (64, 128), (1, 2), 1, True)
    active = cutlass.utils.HardwareInfo().get_max_active_clusters(2) * 1
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    compiled = cute.compile(gemm, a, b, cc, active, stream)
    compiled(a, b, cc, stream)

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared_weight.device:
            raise ValueError('input does not match this prepared projection')
        cx = from_dlpack(x.contiguous().unsqueeze(0).permute(1, 2, 0), assumed_align=16)
        out = torch.empty((gm, gn), device=x.device, dtype=torch.bfloat16)
        cc = from_dlpack(out.unsqueeze(0).permute(1, 2, 0), assumed_align=16)
        a, b = (cute_weight, cx) if True else (cx, cute_weight)
        compiled(a, b, cc, cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return out.t() if True else out
    runner._tuning_resources = {'ab_stage': int(gemm.ab_stage), 'ab_bytes': int(gemm.ab_bytes), 'epi_bytes': int(gemm.epi_bytes), 'threads': gemm.threads_per_cta, 'max_active_clusters': active, 'mma_registers': 232}
    return runner




'CPU template; unpooler_m008 is replaced separately in each independently editable case.'
from cutlass.base_dsl import dsl_user_op as unpooler_m008_dsl_user_op
from cutlass._mlir import ir as unpooler_m008_ir
from cutlass._mlir.dialects import llvm as unpooler_m008_llvm

@unpooler_m008_dsl_user_op
def unpooler_m008_load4(ptr, stream=False, *, loc=None, ip=None):
    op = 'ld.global.nc.L1::no_allocate.L2::256B.v4.u32' if stream else 'ld.global.nc.v4.u32'
    result = unpooler_m008_llvm.inline_asm(unpooler_m008_ir.Type.parse('!llvm.struct<(i32, i32, i32, i32)>'), [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)], op + ' {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', has_side_effects=True, loc=loc, ip=ip)
    return tuple((cutlass.Uint32(unpooler_m008_llvm.extractvalue(cutlass.Uint32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4)))

@unpooler_m008_dsl_user_op
def unpooler_m008_mma(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    args = [v.ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)]
    result = unpooler_m008_llvm.inline_asm(unpooler_m008_ir.Type.parse('!llvm.struct<(f32, f32, f32, f32)>'), args, 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};', '=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f', has_side_effects=True, loc=loc, ip=ip)
    return tuple((cutlass.Float32(unpooler_m008_llvm.extractvalue(cutlass.Float32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4)))

class unpooler_m008_gs:

    def __init__(self, m, n, k, warps, unroll):
        self.m, self.n, self.k = (m, n, k)
        self.warps, self.unroll = (warps, unroll)
        self.tokens = (m + 7) // 8

    @cute.jit
    def __call__(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        self.kernel(w, x, y).launch(grid=(self.n // 16, 1, 1), block=(self.warps * 32, 1, 1), min_blocks_per_mp=1, max_number_threads=(self.warps * 32, 1, 1), preferred_smem_carveout=25, stream=stream)

    @cute.jit
    def load(self, w, x, tile, lane, warp, step, af, bf):
        for u in cutlass.range_constexpr(self.unroll):
            s = warp * (self.k // 32 // self.warps) + step + u
            wp = w.iterator + tile * (self.k // 32) * 512 + s * 512 + lane * 8
            lo = unpooler_m008_load4(wp, True)
            hi = unpooler_m008_load4(wp + 256, True)
            for r in cutlass.range_constexpr(4):
                af[u, r] = lo[r]
                af[u, r + 4] = hi[r]
        for u in cutlass.range_constexpr(self.unroll):
            s = warp * (self.k // 32 // self.warps) + step + u
            for j in cutlass.range_constexpr(self.tokens):
                tok = j * 8 + lane // 4
                v = (cutlass.Uint32(0), cutlass.Uint32(0), cutlass.Uint32(0), cutlass.Uint32(0))
                if tok < self.m:
                    v = unpooler_m008_load4(x.iterator + tok * self.k + s * 32 + 8 * (lane % 4))
                for r in cutlass.range_constexpr(4):
                    bf[u, j, r] = v[r]

    @cute.jit
    def compute(self, af, bf, acc):
        for u in cutlass.range_constexpr(self.unroll):
            for j in cutlass.range_constexpr(self.tokens):
                v = unpooler_m008_mma(af[u, 0], af[u, 4], af[u, 1], af[u, 5], bf[u, j, 0], bf[u, j, 1], acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3])
                v = unpooler_m008_mma(af[u, 2], af[u, 6], af[u, 3], af[u, 7], bf[u, j, 2], bf[u, j, 3], v[0], v[1], v[2], v[3])
                for r in cutlass.range_constexpr(4):
                    acc[j, r] = v[r]

    @cute.kernel
    def kernel(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        lane = tid % 32
        warp = tid // 32
        acc = cute.make_rmem_tensor(cute.make_layout((self.tokens, 4), stride=(4, 1)), cutlass.Float32)
        acc.fill(0.0)
        a0 = cute.make_rmem_tensor(cute.make_layout((self.unroll, 8), stride=(8, 1)), cutlass.Uint32)
        a1 = cute.make_rmem_tensor_like(a0)
        b0 = cute.make_rmem_tensor(cute.make_layout((self.unroll, self.tokens, 4), stride=(self.tokens * 4, 4, 1)), cutlass.Uint32)
        b1 = cute.make_rmem_tensor_like(b0)
        self.load(w, x, tile, lane, warp, 0, a0, b0)
        for s in range(0, self.k // 32 // self.warps, 2 * self.unroll):
            self.load(w, x, tile, lane, warp, s + self.unroll, a1, b1)
            self.compute(a0, b0, acc)
            if s + 2 * self.unroll < self.k // 32 // self.warps:
                self.load(w, x, tile, lane, warp, s + 2 * self.unroll, a0, b0)
            self.compute(a1, b1, acc)
        smem = utils.SmemAllocator()
        if cutlass.const_expr(self.m == 1):
            red = smem.allocate_tensor(cutlass.Float32, cute.make_layout((16, self.warps + 1), stride=(self.warps + 1, 1)))
            if lane % 4 == 0:
                red[lane // 4, warp] = acc[0, 0]
                red[lane // 4 + 8, warp] = acc[0, 2]
            cute.arch.sync_threads()
            for row in range(warp, 16, self.warps):
                v = cutlass.Float32(0.0)
                if lane < self.warps:
                    v = red[row, lane]
                for d in cutlass.range_constexpr(5):
                    v += cute.arch.shuffle_sync_down(v, 16 >> d)
                if lane == 0:
                    y[tile * 16 + row] = v.to(cutlass.BFloat16)
        else:
            ecount = self.tokens * 128
            groups = min(max(self.warps * 32 // ecount, 1), self.warps)
            red = smem.allocate_tensor(cutlass.Float32, cute.make_layout((self.warps + groups, ecount), stride=(ecount, 1)))
            for j in cutlass.range_constexpr(self.tokens):
                for r in cutlass.range_constexpr(4):
                    red[warp, (j * 4 + r) * 32 + lane] = acc[j, r]
            cute.arch.sync_threads()
            if cutlass.const_expr(groups > 1):
                if tid < groups * ecount:
                    e = tid % ecount
                    group = tid // ecount
                    v = cutlass.Float32(0.0)
                    for p in cutlass.range_constexpr(self.warps // groups):
                        v += red[group * (self.warps // groups) + p, e]
                    red[self.warps + group, e] = v
                cute.arch.sync_threads()
            for e in range(tid, ecount, self.warps * 32):
                ln = e % 32
                r = e // 32 % 4
                j = e // 128
                tok = j * 8 + 2 * (ln % 4) + r % 2
                if tok < self.m:
                    v = cutlass.Float32(0.0)
                    if cutlass.const_expr(groups > 1):
                        for p in cutlass.range_constexpr(groups):
                            v += red[self.warps + p, e]
                    else:
                        for p in cutlass.range_constexpr(self.warps):
                            v += red[p, e]
                    y[tok * self.n + tile * 16 + ln // 4 + 8 * (r // 2)] = v.to(cutlass.BFloat16)

unpooler_m008_OPTS = "--opt-level 2 --ptxas-options '--register-usage-level=10'"


def build_unpooler_m008(weight, m=None, n=None, k=None):
    m = 8 if m is None else int(m)
    n = (1024 if m <= 8 else int(weight.shape[0])) if n is None else int(n)
    k = int(weight.shape[1]) if k is None else int(k)
    if weight.dtype != torch.bfloat16 or not weight.is_cuda or m < 1 or n % 16 or k % 32 or (n > weight.shape[0]) or (k > weight.shape[1]):
        raise ValueError('invalid aligned BF16 projection shape')
    if m > 32 or k % 256:
        return None
    warps = 32 if m == 1 else 32
    unroll = 2 if m == 1 else 2
    if k // 32 // warps % (2 * unroll) or k < 32 * warps:
        warps = 4
        unroll = 1
    if k // 32 // warps % (2 * unroll):
        return None
    w = weight[:n, :k].contiguous().view(n // 16, 2, 8, k // 32, 4, 8).permute(0, 3, 1, 2, 4, 5).contiguous().view(-1)
    wc = from_dlpack(w, assumed_align=16)
    x = torch.empty((m * k,), device=w.device, dtype=torch.bfloat16)
    y = torch.empty((m * n,), device=w.device, dtype=torch.bfloat16)
    op = unpooler_m008_gs(m, n, k, warps, unroll)
    fn = cute.compile(op, wc, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), make_fake_stream(), options=unpooler_m008_OPTS)

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != w.device:
            raise ValueError('activation shape/dtype/device mismatch')
        xx = x.contiguous()
        y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        fn(wc, from_dlpack(xx.view(-1), assumed_align=16), from_dlpack(y.view(-1), assumed_align=16), cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    return runner




class unpooler_m256_PersistentGemm:

    def __init__(self, acc_dtype: type[cutlass.Numeric], tile_shape_mn: tuple[int, int], cluster_shape_mn: tuple[int, int], swizzle_size: int, raster_along_m: bool):
        self.acc_dtype = acc_dtype
        self.cluster_shape_mn = cluster_shape_mn
        self.swizzle_size = swizzle_size
        self.raster_along_m = raster_along_m
        self.mma_inst_shape_mn = None
        self.tile_shape_mnk = (*tile_shape_mn, 1)
        self.atom_layout_mnk = (2, 1, 1)
        self.num_mcast_ctas_a = None
        self.num_mcast_ctas_b = None
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.tiled_mma = None
        self.occupancy = 1
        self.num_dma_warp_groups = 1
        self.num_mma_warp_groups = math.prod(self.atom_layout_mnk)
        self.num_warps_per_warp_group = 4
        self.num_threads_per_warp_group = self.num_warps_per_warp_group * 32
        self.threads_per_cta = (self.num_dma_warp_groups + self.num_mma_warp_groups) * self.num_threads_per_warp_group
        self.load_warp_id = 0
        self.epi_store_warp_id = self.num_dma_warp_groups * self.num_warps_per_warp_group
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.smem_capacity = utils.get_smem_capacity_in_bytes('sm_90')
        self.ab_stage = None
        self.epi_stage = None
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.epi_smem_layout_staged = None
        self.epi_tile = None
        self.shared_storage = None
        self.buffer_align_bytes = 1024
        self.num_mma_threads = self.num_mma_warp_groups * self.num_threads_per_warp_group
        self.epilog_sync_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.num_mma_threads)

    def _setup_attributes(self):
        if self.tile_shape_mnk[0] not in [64, 128]:
            raise ValueError('CTA tile shape M must be 64/128')
        if self.tile_shape_mnk[1] not in [64, 128, 256]:
            raise ValueError('CTA tile shape N must be 64/128/256')
        self.tiled_mma = sm90_utils.make_trivial_tiled_mma(self.a_dtype, self.b_dtype, self.a_layout.sm90_mma_major_mode(), self.b_layout.sm90_mma_major_mode(), self.acc_dtype, self.atom_layout_mnk, tiler_mn=(64, self.tile_shape_mnk[1]))
        mma_inst_shape_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.tile_shape_mnk = (self.tile_shape_mnk[0], self.tile_shape_mnk[1], mma_inst_shape_k * mma_inst_tile_k)
        self.cta_layout_mnk = cute.make_layout((*self.cluster_shape_mn, 1))
        self.num_mcast_ctas_a = self.cluster_shape_mn[1]
        self.num_mcast_ctas_b = self.cluster_shape_mn[0]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        is_cooperative = self.atom_layout_mnk == (2, 1, 1)
        self.epi_tile = self._sm90_compute_tile_shape_or_override(self.tile_shape_mnk, self.c_dtype, is_cooperative=is_cooperative)
        self.ab_stage, self.epi_stage = self._compute_stages(self.tile_shape_mnk, self.a_dtype, self.b_dtype, self.epi_tile, self.c_dtype, self.smem_capacity, self.occupancy)
        self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged = self._make_smem_layouts(self.tile_shape_mnk, self.epi_tile, self.a_dtype, self.a_layout, self.b_dtype, self.b_layout, self.ab_stage, self.c_dtype, self.c_layout, self.epi_stage)
        self.ab_bytes = cute.size_in_bytes(self.a_dtype, self.a_smem_layout_staged) + cute.size_in_bytes(self.b_dtype, self.b_smem_layout_staged)
        self.epi_bytes = cute.size_in_bytes(self.c_dtype, self.epi_smem_layout_staged)
        if self.ab_stage <= 1 or self.ab_bytes + self.epi_bytes + 1024 > self.smem_capacity:
            raise ValueError('unsafe persistent shared-memory/pipeline configuration')

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, max_active_clusters: cutlass.Constexpr, stream: cuda.CUstream):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.a_layout = utils.LayoutEnum.from_tensor(a)
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self.c_layout = utils.LayoutEnum.from_tensor(c)
        if cutlass.const_expr(self.a_dtype.width == 16 and self.a_dtype != self.b_dtype):
            raise TypeError(f'Type mismatch: {self.a_dtype} != {self.b_dtype}')
        if cutlass.const_expr(self.a_dtype.width != self.b_dtype.width):
            raise TypeError(f'Type width mismatch: {self.a_dtype.width} != {self.b_dtype.width}')
        if cutlass.const_expr(self.a_dtype.width != 16 and self.a_dtype.width != 8):
            raise TypeError('a_dtype should be float16, float8, or int8 ')
        self._setup_attributes()
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(a, self.a_smem_layout_staged, (self.tile_shape_mnk[0], self.tile_shape_mnk[2]), self.cluster_shape_mn[1])
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(b, self.b_smem_layout_staged, (self.tile_shape_mnk[1], self.tile_shape_mnk[2]), self.cluster_shape_mn[0])
        tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(c, self.epi_smem_layout_staged, self.epi_tile)
        tile_sched_params, grid = self._compute_grid(c, self.tile_shape_mnk, self.cluster_shape_mn, self.swizzle_size, self.raster_along_m, max_active_clusters)

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes]
            sC: cute.struct.Align[cute.struct.MemRange[self.c_dtype, cute.cosize(self.epi_smem_layout_staged)], self.buffer_align_bytes]
        self.shared_storage = SharedStorage
        self.kernel(tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_c, tma_tensor_c, self.tiled_mma, self.cta_layout_mnk, self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged, tile_sched_params).launch(grid=grid, block=[self.threads_per_cta, 1, 1], cluster=(*self.cluster_shape_mn, 1), min_blocks_per_mp=1, stream=stream)
        return

    @cute.kernel
    def kernel(self, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor, tma_atom_c: cute.CopyAtom, mC_mnl: cute.Tensor, tiled_mma: cute.TiledMma, cta_layout_mnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout, epi_smem_layout_staged: cute.ComposedLayout, tile_sched_params: utils.PersistentTileSchedulerParams):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_c)
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)
        a_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=1)
        b_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=0)
        a_mcast_mask = a_mcast_mask if self.is_a_mcast else 0
        b_mcast_mask = b_mcast_mask if self.is_b_mcast else 0
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        tma_copy_bytes = cute.size_in_bytes(self.a_dtype, a_smem_layout) + cute.size_in_bytes(self.b_dtype, b_smem_layout)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()
        mainloop_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        consumer_arrive_cnt = mcast_size * self.num_mma_warp_groups * self.num_warps_per_warp_group
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_arrive_cnt)
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(barrier_storage=mainloop_pipeline_array_ptr, num_stages=self.ab_stage, producer_group=mainloop_pipeline_producer_group, consumer_group=mainloop_pipeline_consumer_group, tx_count=tma_copy_bytes, cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)), defer_sync=True)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sC = storage.sC.get_tensor(epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner)
        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.tile_shape_mnk, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.tile_shape_mnk, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.tile_shape_mnk, (None, None, 0)), (None, None, None))
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        a_cta_crd = cluster_coord_mnk[1]
        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(tma_atom_a, a_cta_crd, a_cta_layout, cute.group_modes(sA, 0, 2), cute.group_modes(gA_mkl, 0, 2))
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(tma_atom_b, b_cta_crd, b_cta_layout, cute.group_modes(sB, 0, 2), cute.group_modes(gB_nkl, 0, 2))
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        mma_warp_group_thread_layout = cute.make_layout(self.num_mma_warp_groups, stride=self.num_threads_per_warp_group)
        thr_mma = tiled_mma.get_slice(mma_warp_group_thread_layout(warp_group_idx - self.num_dma_warp_groups))
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        tCgC = thr_mma.partition_C(gC_mnl)
        acc_shape = tCgC.shape[:3]
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        k_tile_cnt = cute.size(gA_mkl, mode=[3])
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        is_dma_warp_group = warp_group_idx < self.num_dma_warp_groups
        if is_dma_warp_group:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
        if warp_idx == self.load_warp_id:
            tile_sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
            work_tile = tile_sched.initial_work_tile_info()
            mainloop_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                tAgA_mkl = tAgA[None, tile_coord_mnl[0], None, tile_coord_mnl[2]]
                tBgB_nkl = tBgB[None, tile_coord_mnl[1], None, tile_coord_mnl[2]]
                mainloop_producer_state.reset_count()
                for k_tile in range(k_tile_cnt):
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)
                    tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                    tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                    tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                    tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                    cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                    cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                    mainloop_pipeline.producer_commit(mainloop_producer_state)
                    mainloop_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            mainloop_pipeline.producer_tail(mainloop_producer_state)
        if not is_dma_warp_group:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)
            tile_sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
            work_tile = tile_sched.initial_work_tile_info()
            mainloop_consumer_read_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
            mainloop_consumer_release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
            num_k_blocks = cute.size(tCrA, mode=[2])
            copy_atom_r2s = sm90_utils.sm90_get_smem_store_op(self.c_layout, elem_ty_d=self.c_dtype, elem_ty_acc=self.acc_dtype)
            copy_atom_C = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 4), self.c_dtype)
            tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
            tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
            thr_copy_r2s = tiled_copy_r2s.get_slice(tidx - self.num_dma_warp_groups * self.num_threads_per_warp_group)
            tRS_sD = thr_copy_r2s.partition_D(sC)
            tRS_rAcc = tiled_copy_r2s.retile(accumulators)
            rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
            tRS_rD_layout = cute.make_layout(rD_shape[:3])
            tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, self.acc_dtype)
            tRS_rD_out = cute.make_rmem_tensor(tRS_rD_layout.shape, self.c_dtype)
            size_tRS_rD = cute.size(tRS_rD)
            k_pipe_mmas = 1
            prologue_mma_cnt = min(k_pipe_mmas, k_tile_cnt)
            tma_store_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_mma_threads)
            tma_store_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.epi_stage, producer_group=tma_store_producer_group)
            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                gC_mnl_slice = gC_mnl[None, None, *tile_coord_mnl]
                mainloop_consumer_read_state.reset_count()
                mainloop_consumer_release_state.reset_count()
                accumulators.fill(0.0)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                cute.nvgpu.warpgroup.fence()
                for k_tile in range(prologue_mma_cnt):
                    mainloop_pipeline.consumer_wait(mainloop_consumer_read_state)
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                        cute.gemm(tiled_mma, accumulators, tCrA[k_block_coord], tCrB[k_block_coord], accumulators)
                    cute.nvgpu.warpgroup.commit_group()
                    mainloop_consumer_read_state.advance()
                for k_tile in range(prologue_mma_cnt, k_tile_cnt):
                    mainloop_pipeline.consumer_wait(mainloop_consumer_read_state)
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                        cute.gemm(tiled_mma, accumulators, tCrA[k_block_coord], tCrB[k_block_coord], accumulators)
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)
                    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
                    mainloop_consumer_release_state.advance()
                    mainloop_consumer_read_state.advance()
                cute.nvgpu.warpgroup.wait_group(0)
                for k_tile in range(prologue_mma_cnt):
                    mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
                    mainloop_consumer_release_state.advance()
                tCgC_for_tma_partition = cute.zipped_divide(gC_mnl_slice, self.epi_tile)
                bSG_sD, bSG_gD = cute.nvgpu.cpasync.tma_partition(tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), tCgC_for_tma_partition)
                epi_tile_num = cute.size(tCgC_for_tma_partition, mode=[1])
                epi_tile_shape = tCgC_for_tma_partition.shape[1]
                epi_tile_layout = cute.make_layout(epi_tile_shape, stride=(epi_tile_shape[1], 1))
                num_prev_epi_tiles = tile_sched.num_tiles_executed * epi_tile_num
                for epi_idx in cutlass.range_constexpr(epi_tile_num):
                    for epi_v in cutlass.range_constexpr(size_tRS_rD):
                        tRS_rD[epi_v] = tRS_rAcc[epi_idx * size_tRS_rD + epi_v]
                    acc_vec = tRS_rD.load()
                    tRS_rD_out.store(acc_vec.to(self.c_dtype))
                    epi_buffer = (num_prev_epi_tiles + epi_idx) % cute.size(tRS_sD, mode=[3])
                    cute.copy(tiled_copy_r2s, tRS_rD_out, tRS_sD[None, None, None, epi_buffer])
                    cute.arch.fence_proxy('async.shared', space='cta')
                    self.epilog_sync_barrier.arrive_and_wait()
                    gmem_coord = epi_tile_layout.get_hier_coord(epi_idx)
                    if warp_idx == self.epi_store_warp_id:
                        cute.copy(tma_atom_c, bSG_sD[None, epi_buffer], bSG_gD[None, gmem_coord])
                        tma_store_pipeline.producer_commit()
                        tma_store_pipeline.producer_acquire()
                    self.epilog_sync_barrier.arrive_and_wait()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            tma_store_pipeline.producer_tail()

    @staticmethod
    def _compute_stages(tile_shape_mnk: tuple[int, int, int], a_dtype: type[cutlass.Numeric], b_dtype: type[cutlass.Numeric], epi_tile: tuple[int, int], c_dtype: type[cutlass.Numeric], smem_capacity: int, occupancy: int) -> tuple[int, int]:
        a_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        b_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        ab_bytes_per_stage = cute.size(a_shape) * a_dtype.width // 8 + cute.size(b_shape) * b_dtype.width // 8
        c_bytes_per_stage = cute.size(epi_tile) * c_dtype.width // 8
        epi_stage = 4
        epi_bytes = c_bytes_per_stage * epi_stage
        mbar_helpers_bytes = 1024
        ab_stage = (smem_capacity // occupancy - (mbar_helpers_bytes + epi_bytes)) // ab_bytes_per_stage
        return (min(ab_stage, 6), epi_stage)

    @staticmethod
    def _sm90_compute_tile_shape_or_override(tile_shape_mnk: tuple[int, int, int], element_type: type[cutlass.Numeric], is_cooperative: bool=False, epi_tile_override: Optional[tuple[int, int]]=None) -> tuple[int, int]:
        if epi_tile_override is not None:
            return epi_tile_override
        if is_cooperative:
            tile_m = min(128, cute.size(tile_shape_mnk, mode=[0]))
            tile_n = min(32, cute.size(tile_shape_mnk, mode=[1]))
            return (tile_m, tile_n)
        else:
            n_perf = 64 if element_type.width == 8 else 32
            tile_m = min(64, cute.size(tile_shape_mnk, mode=[0]))
            tile_n = min(n_perf, cute.size(tile_shape_mnk, mode=[1]))
            return (tile_m, tile_n)

    @staticmethod
    def _make_smem_layouts(tile_shape_mnk: tuple[int, int, int], epi_tile: tuple[int, int], a_dtype: type[cutlass.Numeric], a_layout: utils.LayoutEnum, b_dtype: type[cutlass.Numeric], b_layout: utils.LayoutEnum, ab_stage: int, c_dtype: type[cutlass.Numeric], c_layout: utils.LayoutEnum, epi_stage: int) -> tuple[cute.ComposedLayout, cute.ComposedLayout, cute.ComposedLayout]:
        a_smem_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        a_is_k_major = a_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
        b_is_k_major = b_layout.sm90_mma_major_mode() == cute.nvgpu.warpgroup.OperandMajorMode.K
        a_major_mode_size = tile_shape_mnk[2 if a_is_k_major else 0]
        a_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(a_layout, a_dtype, a_major_mode_size), a_dtype)
        a_smem_layout_staged = cute.tile_to_shape(a_smem_layout_atom, cute.append(a_smem_shape, ab_stage), order=(0, 1, 2) if a_is_k_major else (1, 0, 2))
        b_smem_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        b_major_mode_size = tile_shape_mnk[2 if b_is_k_major else 1]
        b_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(b_layout, b_dtype, b_major_mode_size), b_dtype)
        b_smem_layout_staged = cute.tile_to_shape(b_smem_layout_atom, cute.append(b_smem_shape, ab_stage), order=(0, 1, 2) if b_is_k_major else (1, 0, 2))
        c_smem_shape = epi_tile
        c_major_mode_size = epi_tile[1] if c_layout.is_n_major_c() else epi_tile[0]
        c_smem_layout_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(c_layout, c_dtype, c_major_mode_size), c_dtype)
        epi_smem_layout_staged = cute.tile_to_shape(c_smem_layout_atom, cute.append(c_smem_shape, epi_stage), order=(1, 0, 2) if c_layout.is_m_major_c() else (0, 1, 2))
        return (a_smem_layout_staged, b_smem_layout_staged, epi_smem_layout_staged)

    @staticmethod
    def _compute_grid(c: cute.Tensor, tile_shape_mnk: tuple[int, int, int], cluster_shape_mn: tuple[int, int], swizzle_size: int, raster_along_m: bool, max_active_clusters: cutlass.Constexpr) -> tuple[int, int, int]:
        c_shape = cute.slice_(tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[0, (None, None, None)].shape
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        tile_sched_params = utils.PersistentTileSchedulerParams(num_ctas_mnl, cluster_shape_mnl, swizzle_size, raster_along_m)
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)
        return (tile_sched_params, grid)

    @staticmethod
    def _make_tma_store_atoms_and_tensors(tensor_c: cute.Tensor, epi_smem_layout_staged: cute.ComposedLayout, epi_tile: tuple[int, int]) -> tuple[cute.CopyAtom, cute.Tensor]:
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cute.nvgpu.cpasync.make_tiled_tma_atom(cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(), tensor_c, epi_smem_layout, epi_tile)
        return (tma_atom_c, tma_tensor_c)

    @staticmethod
    def _make_tma_atoms_and_tensors(tensor: cute.Tensor, smem_layout_staged: cute.ComposedLayout, smem_tile: tuple[int, int], mcast_dim: int) -> tuple[cute.CopyAtom, cute.Tensor]:
        op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp() if mcast_dim == 1 else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        tma_atom, tma_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(op, tensor, smem_layout, smem_tile, num_multicast=mcast_dim)
        return (tma_atom, tma_tensor)

    @staticmethod
    def is_valid_dtypes(a_dtype: Type[cutlass.Numeric], b_dtype: Type[cutlass.Numeric], acc_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], a_major: str, b_major: str) -> bool:
        is_valid = True
        valid_ab_dtypes = {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.Uint8, cutlass.Int8}
        if a_dtype not in valid_ab_dtypes:
            is_valid = False
        if b_dtype not in valid_ab_dtypes:
            is_valid = False
        if a_dtype.width == 16 and a_dtype != b_dtype:
            is_valid = False
        if a_dtype.width != b_dtype.width:
            is_valid = False
        if not a_dtype.is_same_kind(b_dtype):
            is_valid = False
        if a_dtype.width == 8 and a_major != 'k' or (b_dtype.width == 8 and b_major != 'k'):
            is_valid = False
        acc_ab_compatibility = {cutlass.Float32: {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Uint8, cutlass.Int8}}
        if a_dtype not in acc_ab_compatibility[acc_dtype]:
            is_valid = False
        acc_c_compatibility = {cutlass.Float32: {cutlass.Float32, cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float32, cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Float32, cutlass.Float16, cutlass.Int32, cutlass.Int8, cutlass.Uint8}}
        if c_dtype not in acc_c_compatibility[acc_dtype]:
            is_valid = False
        return is_valid

    @staticmethod
    def is_valid_tensor_alignment(m: int, n: int, k: int, l: int, ab_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], a_major: str, b_major: str, c_major: str) -> bool:
        is_valid = True

        def check_contigous_16B_alignment(dtype, is_mode0_major, tensor_shape):
            major_mode_idx = 0 if is_mode0_major else 1
            num_major_elements = tensor_shape[major_mode_idx]
            num_contiguous_elements = 16 * 8 // dtype.width
            return num_major_elements % num_contiguous_elements == 0
        if not check_contigous_16B_alignment(ab_dtype, a_major == 'm', (m, k, l)) or not check_contigous_16B_alignment(ab_dtype, b_major == 'n', (n, k, l)) or (not check_contigous_16B_alignment(c_dtype, c_major == 'm', (m, n, l))):
            is_valid = False
        return is_valid

def build_unpooler_m256(weight, m=None, n=None, k=None):
    m = 256 if m is None else int(m)
    n = (1024 if m <= 8 else 8192) if n is None else int(n)
    k = 4096 if k is None else int(k)
    if (m, n, k) != (256, 8192, 4096):
        return None
    if weight.dtype != torch.bfloat16 or not weight.is_cuda or weight.shape != (n, k):
        raise ValueError('prepared weight must be the CUDA BF16 unpooler matrix')
    prepared_weight = weight.t().contiguous().t() if True else weight.contiguous()
    cute_weight = from_dlpack(prepared_weight.unsqueeze(0).permute(1, 2, 0), assumed_align=16)
    sx = torch.zeros((1, m, k), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    gm, gn = (n, m) if False else (m, n)
    sc = torch.empty((1, gm, gn), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    cx, cc = (from_dlpack(sx, assumed_align=16), from_dlpack(sc, assumed_align=16))
    a, b = (cute_weight, cx) if False else (cx, cute_weight)
    gemm = unpooler_m256_PersistentGemm(cutlass.Float32, (128, 128), (2, 1), 1, True)
    active = cutlass.utils.HardwareInfo().get_max_active_clusters(2) * 1
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    compiled = cute.compile(gemm, a, b, cc, active, stream)
    compiled(a, b, cc, stream)

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared_weight.device:
            raise ValueError('input does not match this prepared projection')
        cx = from_dlpack(x.contiguous().unsqueeze(0).permute(1, 2, 0), assumed_align=16)
        out = torch.empty((gm, gn), device=x.device, dtype=torch.bfloat16)
        cc = from_dlpack(out.unsqueeze(0).permute(1, 2, 0), assumed_align=16)
        a, b = (cute_weight, cx) if False else (cx, cute_weight)
        compiled(a, b, cc, cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return out.t() if False else out
    runner._tuning_resources = {'ab_stage': int(gemm.ab_stage), 'ab_bytes': int(gemm.ab_bytes), 'epi_bytes': int(gemm.epi_bytes), 'threads': gemm.threads_per_cta, 'max_active_clusters': active, 'mma_registers': 232}
    return runner


from cutlass.base_dsl import dsl_user_op as bkzc_op
from cutlass._mlir import ir as bkzc_ir
from cutlass._mlir.dialects import llvm as bkzc_llvm, builtin as bkzc_builtin, cute_nvgpu as bkzc_nvgpu
from cutlass._mlir.dialects import cute as bkzc_cute_ir
from cutlass.cute.core import _Pointer as bkzc_Pointer


def bkzc_ir_of(v, loc, ip):
    if isinstance(v, int):
        v = cutlass.Int32(v)
    return v.ir_value(loc=loc, ip=ip)


@bkzc_op
def bkzc_do(asm, cons, *vals, loc=None, ip=None):
    bkzc_llvm.inline_asm(None, [bkzc_ir_of(v, loc, ip) for v in vals], asm, cons, has_side_effects=True, loc=loc, ip=ip)


@bkzc_op
def bkzc_u32(asm, cons, *vals, loc=None, ip=None):
    return cutlass.Uint32(bkzc_llvm.inline_asm(cutlass.Uint32.mlir_type, [bkzc_ir_of(v, loc, ip) for v in vals], asm, cons,
                                               has_side_effects=True, loc=loc, ip=ip))


@bkzc_op
def bkzc_vec(n, typ, asm, cons, *vals, loc=None, ip=None):
    ty = bkzc_ir.Type.parse("!llvm.struct<(" + ",".join([str(typ.mlir_type)] * n) + ")>")
    r = bkzc_llvm.inline_asm(ty, [bkzc_ir_of(v, loc, ip) for v in vals], asm, cons, has_side_effects=True, loc=loc, ip=ip)
    return tuple(typ(bkzc_llvm.extractvalue(typ.mlir_type, r, [i], loc=loc, ip=ip)) for i in range(n))


@bkzc_op
def bkzc_keep(v, *, loc=None, ip=None):
    typ = type(v)
    return typ(bkzc_llvm.inline_asm(typ.mlir_type, [v.ir_value(loc=loc, ip=ip)], "", "=f,0,~{memory}" if typ is cutlass.Float32
                                    else "=r,0,~{memory}", has_side_effects=True, loc=loc, ip=ip))


@bkzc_op
def bkzc_wgmma(a, dlo, dhi, acc, *, loc=None, ip=None):
    nr = len(acc)
    ins = [bkzc_ir_of(v, loc, ip) for v in (*a, dlo, dhi)] + [v.ir_value(loc=loc, ip=ip) for v in acc]
    d = "{" + ",".join(f"${i}" for i in range(nr)) + "}"
    asm = ("{ .reg .b64 bd; mov.b64 bd, {$" + str(nr + 4) + ", $" + str(nr + 5) + "}; wgmma.mma_async.sync.aligned.m64n"
           + str(2 * nr) + "k16.f32.bf16.bf16 " + d + ", {" + ",".join(f"${nr + i}" for i in range(4)) + "}, bd, 1, 1, 1, 0; }")
    cons = ",".join(["=f"] * nr + ["r"] * 6 + [str(i) for i in range(nr)])
    ty = bkzc_ir.Type.parse("!llvm.struct<(" + ",".join(["f32"] * nr) + ")>")
    r = bkzc_llvm.inline_asm(ty, ins, asm, cons, has_side_effects=True, loc=loc, ip=ip)
    return tuple(cutlass.Float32(bkzc_llvm.extractvalue(cutlass.Float32.mlir_type, r, [i], loc=loc, ip=ip)) for i in range(nr))


def bkzc_lds_u8(a):
    return bkzc_u32("ld.shared.u8 $0, [$1];", "=r,r", a)


def bkzc_lds_u32(a):
    return bkzc_u32("ld.shared.u32 $0, [$1];", "=r,r", a)


def bkzc_lds_v2(a):
    return bkzc_vec(2, cutlass.Uint32, "ld.shared.v2.u32 {$0,$1}, [$2];", "=r,=r,r", a)


def bkzc_lds_v4(a):
    return bkzc_vec(4, cutlass.Uint32, "ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];", "=r,=r,=r,=r,r", a)


def bkzc_lds_f4(a):
    return bkzc_vec(4, cutlass.Float32, "ld.shared.v4.f32 {$0,$1,$2,$3}, [$4];", "=f,=f,=f,=f,r", a)


def bkzc_wait(a, parity):
    bkzc_do("{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra W${:uid}; }",
            "r,r,~{memory}", a, parity)


def bkzc_wait_cluster(a, parity):
    bkzc_do("{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; "
            "@!p bra W${:uid}; }", "r,r,~{memory}", a, parity)


def bkzc_arrive(a):
    bkzc_do("mbarrier.arrive.shared::cta.b64 _, [$0];", "r,~{memory}", a)


def bkzc_pin(v):
    return bkzc_u32("mov.b32 $0, $0;", "=r,0", v)


def bkzc_prmt(a, b, sel):
    return bkzc_u32("prmt.b32 $0, $1, $2, " + str(sel) + ";", "=r,r,r", a, b)


def bkzc_bitsel(a, b, c):
    return bkzc_u32("lop3.b32 $0, $1, $2, $3, 0xE4;", "=r,r,r,r", a, b, c)


def bkzc_tma(dst, desc, k, bar):
    bkzc_do("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1, {$2, 0}], [$3];",
            "r,l,r,r,~{memory}", dst, desc, k, bar)


def bkzc_tmap(x, rows):
    m, k = x.shape
    err, tm = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, cuda.cuuint32_t(2), x.data_ptr(),
        [cuda.cuuint64_t(k), cuda.cuuint64_t(m)], [cuda.cuuint64_t(2 * k)], [cuda.cuuint32_t(64), cuda.cuuint32_t(rows)],
        [cuda.cuuint32_t(1), cuda.cuuint32_t(1)], cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B, cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    assert err == cuda.CUresult.CUDA_SUCCESS, err
    return [cutlass.Int64(v - (1 << 64) if v >= 1 << 63 else v) for v in (int(u) for u in tm.opaque)]


class bkzc_Param:

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return "bkzc_Param"

    def __extract_mlir_values__(self):
        return [self.value]

    def __new_from_mlir_values__(self, values):
        return bkzc_Param(values[0])

    def __extract_mlir_attributes__(self):
        return [bkzc_ir.DictAttr.get({"cute_nvgpu.grid_constant": bkzc_ir.UnitAttr.get()})]

    @staticmethod
    def i32(vals):
        v = bkzc_llvm.mlir_undef(bkzc_ir.Type.parse(f"!llvm.array<{len(vals)} x i32>"))
        for i, x in enumerate(vals):
            v = bkzc_llvm.insertvalue(v, cutlass.Int32(x).ir_value(), position=[i])
        return bkzc_Param(v)

    @staticmethod
    def tmap(vals):
        vt = bkzc_ir.Type.parse("vector<8xi64>")
        v = bkzc_llvm.mlir_undef(bkzc_ir.Type.parse("!llvm.array<2 x vector<8xi64>>"))
        for h in range(2):
            e = bkzc_llvm.mlir_undef(vt)
            for i in range(8):
                e = bkzc_llvm.insertelement(e, cutlass.Int64(vals[8 * h + i]).ir_value(), cutlass.Int32(i).ir_value())
            v = bkzc_llvm.insertvalue(v, e, position=[h])
        return bkzc_Param(v)

    def ptr(self, loc, ip):
        tid = bkzc_cute_ir.PtrType.get_static_typeid()
        bkzc_ir.register_value_caster(tid, replace=True)(lambda v: v)
        try:
            p = bkzc_nvgpu.GetGridConstantPointerOp(self.value, loc=loc, ip=ip).operation.results[0]
        finally:
            bkzc_ir.register_value_caster(tid, replace=True)(bkzc_Pointer)
        return bkzc_builtin.unrealized_conversion_cast([bkzc_llvm.PointerType.get(0)], [p], loc=loc, ip=ip)

    @bkzc_op
    def load(self, idx, *, loc=None, ip=None):
        i32 = bkzc_ir.IntegerType.get_signless(32)
        g = bkzc_llvm.getelementptr(bkzc_llvm.PointerType.get(0), self.ptr(loc, ip),
                                    [cutlass.Int32(idx).ir_value(loc=loc, ip=ip)], [-2147483648], i32,
                                    no_wrap_flags="None", loc=loc, ip=ip)
        return cutlass.Int32(bkzc_llvm.load(i32, g, loc=loc, ip=ip))

    @bkzc_op
    def addr(self, *, loc=None, ip=None):
        return cutlass.Int64(bkzc_llvm.ptrtoint(bkzc_ir.IntegerType.get_signless(64), self.ptr(loc, ip), loc=loc, ip=ip))


bkzc_XREL = 4
bkzc_CFIRST = 0
bkzc_OPTS = "--ptxas-options=--register-usage-level=8"


class bkzc_Kernel:

    def __init__(self, m, n, k, bn, cs, cwg, sp, fmt, smaj):
        self.m, self.n, self.k, self.bn, self.cs, self.cwg, self.sp, self.fmt, self.smaj = m, n, k, bn, cs, cwg, sp, fmt, smaj
        self.kc = kc = 2
        self.xrel = bkzc_XREL
        self.nsa = k // 64 // kc
        self.cb, self.xb = kc * 8192, kc * bn * 128
        recv = (sp - 1) * 4 * 16 * bn * 4
        outst = (bn * 144 + 1023) // 1024 * 1024
        red = (cwg - 1) * 128 * (bn // 2) * 4
        sizes = (cs * kc * 4 + 7) // 8 * 8
        fixed = cs * self.cb + outst + red + recv + (2 * cs + 1) * 8 + sizes + 520
        xs = cs + cwg
        while xs > cs and fixed + xs * (self.xb + 8) > 227 * 1024:
            xs -= 1
        self.xs = xs
        self.o_x = cs * self.cb
        self.o_out = self.o_x + xs * self.xb
        self.o_red = self.o_out + outst
        self.o_recv = self.o_red + red
        self.o_bar = self.o_recv + recv
        self.o_sizes = self.o_bar + (2 * cs + 1 + xs) * 8
        self.o_tbl = self.o_sizes + sizes
        self.tbl_row = -(-self.nsa // sp) * (kc + 1)
        assert self.tbl_row <= 128 * cwg + 32, "one table entry per thread"
        self.smem = self.o_tbl + (((self.nsa * (kc + 1) if smaj else k // 64) + 1) * 4 + 7) // 8 * 8

    @cute.jit
    def __call__(self, w: cute.Tensor, tbl: cute.Tensor, tm: list, y: cute.Tensor, first: list, stream: cuda.CUstream):
        self.kernel(w, tbl, bkzc_Param.i32(first), bkzc_Param.tmap(tm), y).launch(
            grid=(self.n // 64, 1, self.sp), block=(128 * self.cwg + 32, 1, 1), cluster=(1, 1, self.sp), smem=self.smem,
            min_blocks_per_mp=1, max_number_threads=[128 * self.cwg + 32, 1, 1], stream=stream)

    @cute.jit
    def words(self, h0, h1, s0, s1, nv, f, fo: cutlass.Constexpr):
        b4 = bkzc_prmt(h0, h1, 0x4400)
        sw = (s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3])
        for q in cutlass.range_constexpr(4):
            if cutlass.const_expr(self.fmt == 0):
                for h in cutlass.range_constexpr(2):
                    e = b4 - ((nv[q] >> (4 * h)) & cutlass.Uint32(0x0F0F0F0F))
                    lo = bkzc_bitsel(e << 7, sw[2 * q + h], cutlass.Uint32(0x80808080))
                    hi = bkzc_bitsel(sw[2 * q + h], e >> 1, cutlass.Uint32(0x80808080))
                    f[fo + 4 * q + 2 * h] = bkzc_prmt(lo, hi, 0x5140)
                    f[fo + 4 * q + 2 * h + 1] = bkzc_prmt(lo, hi, 0x7362)
            else:
                hia = b4 + (nv[q] & cutlass.Uint32(0x87878787))
                hib = b4 + ((nv[q] >> 4) & cutlass.Uint32(0x07070707)) + ((nv[q] << 4) & cutlass.Uint32(0x80808080))
                f[fo + 4 * q] = bkzc_prmt(sw[2 * q], hia, 0x5140)
                f[fo + 4 * q + 1] = bkzc_prmt(sw[2 * q], hia, 0x7362)
                f[fo + 4 * q + 2] = bkzc_prmt(sw[2 * q + 1], hib, 0x5140)
                f[fo + 4 * q + 3] = bkzc_prmt(sw[2 * q + 1], hib, 0x7362)

    @cute.jit
    def patch(self, cbox, size, h0, h1, f, fo: cutlass.Constexpr, o_raw, o_rawbox):
        if size == 8192:
            for j in cutlass.range_constexpr(4):
                v = bkzc_lds_v4(cbox + o_rawbox + 16 * j)
                for q in cutlass.range_constexpr(4):
                    f[fo + 4 * j + q] = v[q]
        else:
            if h0 >= 0xC0:
                rr = cbox + o_raw + (h0 - 0xC0) * 128
                for q in cutlass.range_constexpr(4):
                    f[fo + 4 * q] = bkzc_lds_u32(rr + 32 * q)
                    f[fo + 4 * q + 2] = bkzc_lds_u32(rr + 32 * q + 16)
            if h1 >= 0xC0:
                rr = cbox + o_raw + (h1 - 0xC0) * 128
                for q in cutlass.range_constexpr(4):
                    f[fo + 4 * q + 1] = bkzc_lds_u32(rr + 32 * q)
                    f[fo + 4 * q + 3] = bkzc_lds_u32(rr + 32 * q + 16)

    @cute.jit
    def stage(self, i, ns, t, f, accs, cs, cph, xsl, xprev, a_ring, a_full, a_empty, a_xempty, a_sizes, dlo0, dhi,
              o_hdr, o_s, o_n, o_raw, o_rawbox):
        bkzc_wait(a_full + 8 * cs, cph)
        c0 = a_ring + cs * self.cb
        sz = bkzc_lds_v2(a_sizes + 8 * cs)
        c1 = c0 + sz[0]
        h00 = bkzc_lds_u8(c0 + o_hdr)
        h01 = bkzc_lds_u8(c0 + o_hdr + 8)
        h10 = bkzc_lds_u8(c1 + o_hdr)
        h11 = bkzc_lds_u8(c1 + o_hdr + 8)
        s00 = bkzc_lds_v4(c0 + o_s)
        s01 = bkzc_lds_v4(c0 + o_s + 16)
        n0 = bkzc_lds_v4(c0 + o_n)
        s10 = bkzc_lds_v4(c1 + o_s)
        s11 = bkzc_lds_v4(c1 + o_s + 16)
        n1 = bkzc_lds_v4(c1 + o_n)
        self.words(h00, h01, s00, s01, n0, f, 0)
        self.words(h10, h11, s10, s11, n1, f, 16)
        if sz[0] != 6208:
            self.patch(c0, sz[0], h00, h01, f, 0, o_raw, o_rawbox)
        if sz[1] != 6208:
            self.patch(c1, sz[1], h10, h11, f, 16, o_raw, o_rawbox)
        for q in cutlass.range_constexpr(32):
            f[q] = bkzc_keep(f[q])
        cute.arch.sync_warp()
        if t % 32 == 0 and i + self.cs < ns:
            bkzc_arrive(a_empty + 8 * cs)
        for q in cutlass.range_constexpr(self.bn):
            accs[q] = bkzc_keep(accs[q])
        cute.nvgpu.warpgroup.wait_group(0)
        for q in cutlass.range_constexpr(self.bn):
            accs[q] = bkzc_keep(accs[q])
        if i >= self.cwg and t % (128 // self.xrel) == 0 and i - self.cwg + self.xs < ns:
            bkzc_arrive(a_xempty + 8 * xprev)
        cute.nvgpu.warpgroup.fence()
        dlo = dlo0 + ((xsl * self.xb) >> 4)
        hb = self.bn // 2
        for j in cutlass.range_constexpr(self.kc):
            for kk in cutlass.range_constexpr(4):
                a = (j * 4 + kk) % 2
                r = bkzc_wgmma(tuple(f[16 * j + 4 * kk + u] for u in range(4)), dlo + ((j * self.bn * 128) >> 4) + 2 * kk,
                               dhi, tuple(accs[a * hb + q] for q in range(hb)))
                for q in cutlass.range_constexpr(hb):
                    accs[a * hb + q] = r[q]
        cute.nvgpu.warpgroup.commit_group()
        for q in cutlass.range_constexpr(self.bn):
            accs[q] = bkzc_keep(accs[q])
        cs2 = cs + self.cwg
        wrap = cutlass.Int32(cs2 >= self.cs)
        xs2 = xsl + self.cwg
        return cs2 - self.cs * wrap, cph ^ wrap, xs2 - self.xs * cutlass.Int32(xs2 >= self.xs), xsl

    @cute.jit
    def produce(self, w, tm, soff, sizes, base, a_full, a_empty, a_xempty, st0, ns):
        cs, kc = self.cs, self.kc
        desc = tm.addr()
        stride = kc + 1 if self.smaj else kc
        for i in range(ns):
            s = i % cs
            if i >= cs:
                bkzc_wait(a_empty + 8 * s, ((i // cs) - 1) & 1)
            xsl = i % self.xs
            if i >= self.xs:
                bkzc_wait(a_xempty + 8 * xsl, ((i // self.xs) - 1) & 1)
            o0 = soff[i * stride]
            for j in cutlass.range_constexpr(kc):
                sizes[s * kc + j] = soff[i * stride + j + 1] - soff[i * stride + j]
            nbytes = soff[i * stride + kc] - o0
            if i == 0:
                bkzc_arrive(a_full)
            else:
                bkzc_do("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r,~{memory}", a_full + 8 * s,
                        nbytes + self.xb)
                bkzc_do("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
                        "r,l,r,r,~{memory}", base + s * self.cb, (w.iterator + o0).toint(), nbytes, a_full + 8 * s)
                for j in cutlass.range_constexpr(kc):
                    bkzc_tma(base + self.o_x + xsl * self.xb + j * self.bn * 128, desc, ((st0 + i) * kc + j) * 64,
                             a_full + 8 * s)

    @cute.jit
    def consume(self, tid, rt, ks, ns, smem, base, a_full, a_empty, a_xempty, a_rbar, y):
        cwg, sp, bn = self.cwg, self.sp, self.bn
        g = cute.arch.make_warp_uniform(tid // 128)
        t = tid % 128
        accs = cute.make_rmem_tensor(cute.make_layout(bn), cutlass.Float32)
        accs.fill(0.0)
        frag0 = cute.make_rmem_tensor(cute.make_layout(32), cutlass.Uint32)
        frag1 = cute.make_rmem_tensor(cute.make_layout(32), cutlass.Uint32)
        dlo0 = cutlass.Uint32(((base + self.o_x) & 0x3FFFF) >> 4) | cutlass.Uint32(1 << 16)
        dhi = cutlass.Uint32(0x40000040)
        o_hdr = bkzc_pin(cutlass.Uint32((t // 32) * 16 + (t % 32) // 4))
        o_s = bkzc_pin(cutlass.Uint32(64 + 32 * t))
        o_n = bkzc_pin(cutlass.Uint32(64 + 4096 + 16 * t))
        o_raw = bkzc_pin(cutlass.Uint32(6208 + 4 * (t % 4)))
        o_rawbox = bkzc_pin(cutlass.Uint32(64 * t))
        a_ring = cutlass.Uint32(base)
        a_sizes = cutlass.Uint32(base + self.o_sizes)
        ua_full, ua_empty, ua_xempty = cutlass.Uint32(a_full), cutlass.Uint32(a_empty), cutlass.Uint32(a_xempty)
        ccs = g
        cph = cutlass.Int32(0)
        xsl = g
        xprev = cutlass.Int32(0)
        npair = (ns - cwg - g + 2 * cwg - 1) // (2 * cwg)
        for p in range(npair):
            i = g + p * 2 * cwg
            ccs, cph, xsl, xprev = self.stage(i, ns, t, frag0, accs, ccs, cph, xsl, xprev, a_ring, ua_full, ua_empty,
                                              ua_xempty, a_sizes, dlo0, dhi, o_hdr, o_s, o_n, o_raw, o_rawbox)
            for q in cutlass.range_constexpr(32):
                frag1[q] = bkzc_keep(frag1[q])
            ccs, cph, xsl, xprev = self.stage(i + cwg, ns, t, frag1, accs, ccs, cph, xsl, xprev, a_ring, ua_full,
                                              ua_empty, ua_xempty, a_sizes, dlo0, dhi, o_hdr, o_s, o_n, o_raw, o_rawbox)
            for q in cutlass.range_constexpr(32):
                frag0[q] = bkzc_keep(frag0[q])
        i = g + npair * 2 * cwg
        if i < ns:
            self.stage(i, ns, t, frag0, accs, ccs, cph, xsl, xprev, a_ring, ua_full, ua_empty, ua_xempty, a_sizes,
                       dlo0, dhi, o_hdr, o_s, o_n, o_raw, o_rawbox)
        cute.nvgpu.warpgroup.wait_group(0)
        for q in cutlass.range_constexpr(32):
            frag0[q] = bkzc_keep(frag0[q])
            frag1[q] = bkzc_keep(frag1[q])
        hb = bn // 2
        acc = cute.make_rmem_tensor(cute.make_layout(hb), cutlass.Float32)
        for q in cutlass.range_constexpr(hb):
            acc[q] = bkzc_keep(accs[q]) + bkzc_keep(accs[hb + q])
        red = cute.make_tensor(cute.recast_ptr(smem + self.o_red, dtype=cutlass.Float32),
                               cute.make_layout(max(1, (cwg - 1) * 128 * hb)))
        if cutlass.const_expr(cwg > 1):
            if g > 0:
                for q in cutlass.range_constexpr(hb):
                    red[((g - 1) * hb + q) * 128 + t] = acc[q]
            bkzc_do("bar.sync 2, $0;", "r,~{memory}", 128 * cwg)
        if g == 0:
            for pp in cutlass.range_constexpr(cwg - 1):
                for q in cutlass.range_constexpr(hb):
                    acc[q] = acc[q] + red[(pp * hb + q) * 128 + t]
            wq = t // 32
            l = t % 32
            last = cutlass.Int32(1)
            if cutlass.const_expr(sp > 1):
                bkzc_do("barrier.cluster.wait.acquire.aligned;", "~{memory}")
                a_recv = cutlass.Uint32(base + self.o_recv)
                if ks != sp - 1:
                    last = cutlass.Int32(0)
                    rdst = bkzc_u32("mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r",
                                    a_recv + ((ks * 4 + wq) * 16 * bn + l * 4) * 4, sp - 1)
                    rb = bkzc_u32("mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", cutlass.Uint32(a_rbar), sp - 1)
                    for j4 in cutlass.range_constexpr(bn // 8):
                        bkzc_do("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$1, $2, $3, $4}, [$5];",
                                "r,f,f,f,f,r,~{memory}", rdst + j4 * 512, acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2],
                                acc[4 * j4 + 3], rb)
                else:
                    bkzc_wait_cluster(cutlass.Uint32(a_rbar), 0)
                    for pp in cutlass.range_constexpr(sp - 1):
                        for j4 in cutlass.range_constexpr(bn // 8):
                            v = bkzc_lds_f4(a_recv + (((pp * 4 + wq) * 16 * bn + l * 4) + j4 * 128) * 4)
                            for u in cutlass.range_constexpr(4):
                                acc[4 * j4 + u] = acc[4 * j4 + u] + v[u]
            if last == 1:
                ost = cute.make_tensor(cute.recast_ptr(smem + self.o_out, dtype=cutlass.BFloat16), cute.make_layout(bn * 72))
                for j in cutlass.range_constexpr(bn // 8):
                    for q in cutlass.range_constexpr(4):
                        ost[(8 * j + 2 * (l % 4) + (q & 1)) * 72 + 16 * wq + l // 4 + 8 * (q >> 1)] = \
                            acc[4 * j + q].to(cutlass.BFloat16)
                bkzc_do("bar.sync 1, 128;", "~{memory}")
                a_out = cutlass.Uint32(base + self.o_out)
                for it in cutlass.range_constexpr((bn * 8 + 127) // 128):
                    e = t + it * 128
                    tok = e // 8
                    if e < bn * 8 and tok < self.m:
                        dst = (y.iterator + tok * self.n + rt * 64 + (e % 8) * 8).toint()
                        bkzc_do("{ .reg .b32 a, b, c, d; ld.shared.v4.b32 {a, b, c, d}, [$0]; "
                                "st.global.v4.b32 [$1], {a, b, c, d}; }", "r,l,~{memory}",
                                a_out + tok * 144 + (e % 8) * 16, dst)

    @cute.kernel
    def kernel(self, w: cute.Tensor, tbl: cute.Tensor, first: bkzc_Param, tm: bkzc_Param, y: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        rt, _, ks = cute.arch.block_idx()
        cs, kc, cwg, sp, bn = self.cs, self.kc, self.cwg, self.sp, self.bn
        st0 = cutlass.Int32(0)
        ns = cutlass.Int32(self.nsa)
        if cutlass.const_expr(sp > 1):
            st0 = ks * self.nsa // sp
            ns = (ks + 1) * self.nsa // sp - st0
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        base = smem.toint()
        a_full = base + self.o_bar
        a_empty = a_full + 8 * cs
        a_rbar = a_full + 16 * cs
        a_xempty = a_rbar + 8
        soff = cute.make_tensor(cute.recast_ptr(smem + self.o_tbl, dtype=cutlass.Int32), cute.make_layout(self.tbl_row))
        sizes = cute.make_tensor(cute.recast_ptr(smem + self.o_sizes, dtype=cutlass.Int32), cute.make_layout(cs * kc))
        if tid == 128 * cwg:
            desc = tm.addr()
            bkzc_do("prefetch.tensormap [$0];", "l,~{memory}", desc)
            for s in cutlass.range_constexpr(cs):
                bkzc_do("mbarrier.init.shared::cta.b64 [$0], 1;", "r", a_full + 8 * s)
                bkzc_do("mbarrier.init.shared::cta.b64 [$0], 4;", "r", a_empty + 8 * s)
            for s in cutlass.range_constexpr(self.xs):
                bkzc_do(f"mbarrier.init.shared::cta.b64 [$0], {self.xrel};", "r", a_xempty + 8 * s)
            if cutlass.const_expr(sp > 1):
                bkzc_do("mbarrier.init.shared::cta.b64 [$0], 1;", "r", a_rbar)
                rbytes = cutlass.Int32(0)
                if ks == sp - 1:
                    rbytes = cutlass.Int32((sp - 1) * 4 * 16 * bn * 4)
                bkzc_do("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r,~{memory}", a_rbar, rbytes)
            bkzc_do("fence.mbarrier_init.release.cluster;", "~{memory}")
            bkzc_do("mbarrier.expect_tx.shared::cta.b64 [$0], $1;", "r,r,~{memory}", a_full, kc * 8192 + self.xb)
            src = (w.iterator + first.load(rt * sp + ks)).toint()
            bkzc_do("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
                    "r,l,r,r,~{memory}", base, src, kc * 8192, a_full)
            for j in cutlass.range_constexpr(kc):
                bkzc_tma(base + self.o_x + j * bn * 128, desc, (st0 * kc + j) * 64, a_full)
        if cutlass.const_expr(self.smaj):
            if tid < ns * (kc + 1):
                soff[tid] = tbl[(rt * sp + ks) * self.tbl_row + tid]
        else:
            if tid < ns * kc + 1:
                soff[tid] = tbl[rt * (self.k // 64) + st0 * kc + tid]
        cute.arch.sync_threads()
        if cutlass.const_expr(sp > 1):
            bkzc_do("barrier.cluster.arrive.relaxed.aligned;", "~{memory}")
        if cutlass.const_expr(bkzc_CFIRST):
            if tid < 128 * cwg:
                self.consume(tid, rt, ks, ns, smem, base, a_full, a_empty, a_xempty, a_rbar, y)
            elif tid == 128 * cwg:
                self.produce(w, tm, soff, sizes, base, a_full, a_empty, a_xempty, st0, ns)
        else:
            if tid >= 128 * cwg:
                if tid == 128 * cwg:
                    self.produce(w, tm, soff, sizes, base, a_full, a_empty, a_xempty, st0, ns)
            else:
                self.consume(tid, rt, ks, ns, smem, base, a_full, a_empty, a_xempty, a_rbar, y)


bkzc_CFG = {
    ("qkv_gate", 8): (9, 3, 3, 1, False), ("qkv_gate", 16): (9, 3, 3, 1, False), ("qkv_gate", 32): (8, 2, 3, 1, False),
    ("pooler", 8): (9, 3, 2, 0, True), ("pooler", 16): (9, 3, 2, 0, True), ("pooler", 32): (8, 2, 2, 0, True),
    ("unpooler", 32): (8, 2, 1, 0, True),
}
bkzc_NK = {"qkv_gate": (2304, 8192), "pooler": (4096, 8192), "unpooler": (8192, 4096)}


def bkzc_frag_index(device):
    t = torch.arange(128, device=device)[:, None]
    j = torch.arange(32, device=device)[None, :]
    w, l = t // 32, t % 32
    s, a, p = j // 8, (j // 2) % 4, j % 2
    return (16 * w + l // 4 + 8 * (a & 1)) * 64 + 16 * s + 2 * (l % 4) + p + 8 * (a >> 1)


def bkzc_encode(w, fmt):
    n, k = w.shape
    nb = (n // 64) * (k // 64)
    dev = w.device
    u = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3)
    u = u.reshape(nb, 64, 64)
    e = (u >> 7) & 0xFF
    base = e.amax(-1)
    c7 = (base >> 1) - 7
    if fmt == 1:
        row_raw = (c7 < 0) | ((e.amin(-1) >> 1) < c7)
    else:
        row_raw = (base >= 0xC0) | ((base - e.amin(-1)) > 15)
    nraw = row_raw.sum(-1)
    box_raw = nraw >= 16
    size = torch.where(box_raw, 8192, 6208 + 128 * nraw).to(torch.int64)
    off = torch.zeros(nb + 1, dtype=torch.int64, device=dev)
    off[1:] = torch.cumsum(size, 0)
    ridx = torch.cumsum(row_raw.to(torch.int32), -1) - row_raw.to(torch.int32)
    hdr = torch.where(row_raw, 0xC0 + ridx, c7 if fmt == 1 else base)
    keep = (~row_raw)[:, :, None]
    fi = bkzc_frag_index(dev).reshape(-1)
    if fmt == 1:
        sm = torch.where(keep, u & 0xFF, 0).view(nb, 4096)[:, fi]
        g = torch.where(keep, (e >> 1) - c7[:, :, None], 0).view(nb, 4096)[:, fi].view(nb, 512, 8)
        sg = torch.where(keep, u >> 15, 0).view(nb, 4096)[:, fi].view(nb, 512, 8)
        nib = g[..., :4] | (sg[..., 4:] << 3) | (g[..., 4:] << 4) | (sg[..., :4] << 7)
    else:
        sm = torch.where(keep, ((u >> 15) << 7) | (u & 0x7F), 0).view(nb, 4096)[:, fi]
        d = torch.where(keep, base[:, :, None] - e, 0).view(nb, 4096)[:, fi].view(nb, 512, 8)
        nib = d[..., :4] | (d[..., 4:] << 4)
    t = torch.zeros((nb, 8192), dtype=torch.uint8, device=dev)
    t[:, :64] = hdr.to(torch.uint8)
    t[:, 64:4160] = sm.to(torch.uint8)
    t[:, 4160:6208] = nib.to(torch.uint8).view(nb, 2048)
    img = u.to(torch.int16).contiguous().view(torch.uint8).view(nb, 64, 128)
    sel = row_raw & ~box_raw[:, None]
    if bool(sel.any()):
        b, r = sel.nonzero(as_tuple=True)
        dest = (b * 8192 + 6208 + 128 * ridx[b, r].to(torch.int64))[:, None] + torch.arange(128, device=dev)[None, :]
        t.view(-1)[dest.reshape(-1)] = img[b, r].reshape(-1)
    if bool(box_raw.any()):
        t[box_raw] = u[box_raw].view(-1, 4096)[:, fi].to(torch.int16).contiguous().view(torch.uint8).view(-1, 8192)
    mask = torch.arange(8192, device=dev)[None, :] < size[:, None]
    return torch.cat([t[mask], torch.zeros(16384, dtype=torch.uint8, device=dev)]), off


def bkzc_stage_major(buf, off, n, k, kc, sp):
    kt, nt = k // 64, n // 64
    nsa = kt // kc
    nsm = -(-nsa // sp)
    off_l = off.cpu()
    order, slots = [], []
    for i in range(nsm):
        for rt in range(nt):
            for ks in range(sp):
                st0 = ks * nsa // sp
                if i < (ks + 1) * nsa // sp - st0:
                    for j in range(kc):
                        order.append(rt * kt + (st0 + i) * kc + j)
                        slots.append((rt * sp + ks) * nsm * (kc + 1) + i * (kc + 1) + j)
    order = torch.tensor(order, dtype=torch.int64)
    slots = torch.tensor(slots, dtype=torch.int64)
    size = off_l[order + 1] - off_l[order]
    start = torch.cumsum(size, 0) - size
    tbl = torch.zeros(nt * sp * nsm * (kc + 1), dtype=torch.int64)
    tbl[slots] = start
    last = (slots % (kc + 1)) == kc - 1
    tbl[slots[last] + 1] = start[last] + size[last]
    dev = buf.device
    total = int(size.sum())
    src = (torch.repeat_interleave(off_l[order].to(dev) - start.to(dev), size.to(dev), output_size=total)
           + torch.arange(total, device=dev))
    out = torch.cat([buf[src], torch.zeros(16384, dtype=torch.uint8, device=dev)])
    tbl = tbl.view(nt * sp, nsm * (kc + 1))
    return out, tbl.to(torch.int32).reshape(-1).to(dev), tbl[:, 0].tolist()


def bkzc_operands(layer, m, n, k):
    cs, cwg, sp, fmt, smaj = bkzc_CFG[(layer, m)]
    op = bkzc_Kernel(m, n, k, m, cs, cwg, sp, fmt, smaj)
    tbl = (n // 64) * sp * op.tbl_row if smaj else (n // 64) * (k // 64) + 1
    return op, n * k * 2 + 16384, tbl, (n // 64) * sp


def bkzc_compile(op, wlen, tlen, ncta):
    def fake(dtype, shape):
        return cute.runtime.make_fake_tensor(dtype, shape, stride=(1,) if len(shape) == 1 else (shape[1], 1),
                                            assumed_align=16)
    args = (op, fake(cutlass.Uint8, (wlen,)), fake(cutlass.Int32, (tlen,)), [cutlass.Int64(0)] * 16,
            fake(cutlass.BFloat16, (op.m, op.n)), [cutlass.Int32(0)] * ncta, make_fake_stream())
    opts = bkzc_OPTS if isinstance(op, bkzc_Kernel) else ""
    return cute.compile(*args, options=opts) if opts else cute.compile(*args)


def bkzc_build(layer, m, weight):
    n, k = bkzc_NK[layer]
    op, wlen, tlen, ncta = bkzc_operands(layer, m, n, k)
    buf, off = bkzc_encode(weight[:n].contiguous(), op.fmt)
    if op.smaj:
        buf, tbl, first = bkzc_stage_major(buf, off, n, k, op.kc, op.sp)
    else:
        kt = k // 64
        first = [int(off[rt * kt + (ks * op.nsa // op.sp) * op.kc]) for rt in range(n // 64) for ks in range(op.sp)]
        tbl = off.to(torch.int32)
    wp = torch.zeros(wlen, dtype=torch.uint8, device=weight.device)
    wp[:buf.numel()] = buf
    tbl = tbl.contiguous()
    assert tbl.numel() == tlen and len(first) == ncta
    fn = bkzc_compile(op, wlen, tlen, ncta)
    wt, tt = from_dlpack(wp, assumed_align=16), from_dlpack(tbl, assumed_align=16)

    def runner(x):
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        fn(wt, tt, bkzc_tmap(x, m), from_dlpack(y, assumed_align=16), first,
           cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner.keep = (wp, tbl, op)
    runner.packed_bytes = buf.numel() - 16384
    return runner


def build_qkv_gate_m008(weight, m=None, n=None, k=None):
    return bkzc_build("qkv_gate", 8, weight)


def build_qkv_gate_m016(weight, m=None, n=None, k=None):
    return bkzc_build("qkv_gate", 16, weight)


def build_qkv_gate_m032(weight, m=None, n=None, k=None):
    return bkzc_build("qkv_gate", 32, weight)


def build_pooler_m008(weight, m=None, n=None, k=None):
    return bkzc_build("pooler", 8, weight)


def build_pooler_m016(weight, m=None, n=None, k=None):
    return bkzc_build("pooler", 16, weight)


def build_pooler_m032(weight, m=None, n=None, k=None):
    return bkzc_build("pooler", 32, weight)


def build_unpooler_m032(weight, m=None, n=None, k=None):
    return bkzc_build("unpooler", 32, weight)


class unpooler_m128_Bkm(bkzc_Kernel):

    def __init__(self, m, n, k, cs):
        self.m, self.n, self.k, self.cs, self.fmt = m, n, k, cs, 1
        self.slot = 2 * 8192 + 128 * 128
        self.o_recv = cs * self.slot
        self.o_bar = self.o_recv + 128 * 64 * 4
        self.o_tbl = self.o_bar + (2 * cs + 3) * 8
        self.smem = self.o_tbl + 2 * 132 * 4

    @cute.jit
    def __call__(self, w: cute.Tensor, tbl: cute.Tensor, tm: list, y: cute.Tensor, first: list, stream: cuda.CUstream):
        self.kernel(w, tbl, bkzc_Param.i32(first), bkzc_Param.tmap(tm), y).launch(
            grid=(self.n // 128, 2, 1), block=(288, 1, 1), cluster=(1, 2, 1), smem=self.smem, min_blocks_per_mp=1,
            stream=stream)

    @cute.jit
    def decode(self, i, f, a_ring, a_full, sz, o_hdr, o_s, o_n, o_raw, o_rawbox):
        s = i % self.cs
        bkzc_wait(a_full + 8 * s, (i // self.cs) & 1)
        cbox = a_ring + s * self.slot
        h0 = bkzc_lds_u8(cbox + o_hdr)
        h1 = bkzc_lds_u8(cbox + o_hdr + 8)
        s0 = bkzc_lds_v4(cbox + o_s)
        s1 = bkzc_lds_v4(cbox + o_s + 16)
        nv = bkzc_lds_v4(cbox + o_n)
        self.words(h0, h1, s0, s1, nv, f, 0)
        if sz != 6208:
            self.patch(cbox, sz, h0, h1, f, 0, o_raw, o_rawbox)

    @cute.jit
    def issue(self, i, f, acc, d0, dhi):
        dl = d0 + (((i % self.cs) * self.slot) >> 4)
        for q in cutlass.range_constexpr(16):
            f[q] = bkzc_keep(f[q])
        for q in cutlass.range_constexpr(64):
            acc[q] = bkzc_keep(acc[q])
        cute.nvgpu.warpgroup.fence()
        for kk in cutlass.range_constexpr(4):
            r = bkzc_wgmma(tuple(f[4 * kk + u] for u in range(4)), dl + 2 * kk, dhi, tuple(acc[q] for q in range(64)))
            for q in cutlass.range_constexpr(64):
                acc[q] = r[q]
        cute.nvgpu.warpgroup.commit_group()
        for q in cutlass.range_constexpr(64):
            acc[q] = bkzc_keep(acc[q])

    @cute.jit
    def step(self, i, f, fo, acc, ns, t, so, a_ring, a_full, a_empty, d0, dhi, o_hdr, o_s, o_n, o_raw, o_rawbox):
        self.decode(i, f, a_ring, a_full, so[i + 1] - so[i], o_hdr, o_s, o_n, o_raw, o_rawbox)
        self.issue(i, f, acc, d0, dhi)
        cute.nvgpu.warpgroup.wait_group(1)
        for q in cutlass.range_constexpr(64):
            acc[q] = bkzc_keep(acc[q])
        for q in cutlass.range_constexpr(16):
            fo[q] = bkzc_keep(fo[q])
        if i - 1 + self.cs < ns and t % 32 == 0:
            bkzc_arrive(a_empty + 8 * ((i - 1) % self.cs))

    @cute.kernel
    def kernel(self, w: cute.Tensor, tbl: cute.Tensor, first: bkzc_Param, tm: bkzc_Param, y: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        p, ks, _ = cute.arch.block_idx()
        cs, kt = self.cs, self.k // 64
        st0 = ks * (kt // 2)
        ns = (ks + 1) * kt // 2 - st0
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        base = smem.toint()
        a_full = base + self.o_bar
        a_empty = a_full + 8 * cs
        a_rbar = a_empty + 8 * cs
        soff = cute.make_tensor(cute.recast_ptr(smem + self.o_tbl, dtype=cutlass.Int32), cute.make_layout(264))
        if tid == 256:
            bkzc_do("prefetch.tensormap [$0];", "l,~{memory}", tm.addr())
            for s in cutlass.range_constexpr(cs):
                bkzc_do("mbarrier.init.shared::cta.b64 [$0], 1;", "r", a_full + 8 * s)
                bkzc_do("mbarrier.init.shared::cta.b64 [$0], 8;", "r", a_empty + 8 * s)
            bkzc_do("mbarrier.init.shared::cta.b64 [$0], 1;", "r", a_rbar)
            bkzc_do("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r,~{memory}", a_rbar, 128 * 64 * 4)
            bkzc_do("fence.mbarrier_init.release.cluster;", "~{memory}")
            bkzc_do("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r,~{memory}", a_full, 2 * 8192 + 128 * 128)
            cta = p * 2 + ks
            for r in cutlass.range_constexpr(2):
                src = (w.iterator + first.load(2 * cta + r)).toint()
                bkzc_do("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
                        "r,l,r,r,~{memory}", base + r * 8192, src, 8192, a_full)
            bkzc_tma(base + 2 * 8192, tm.addr(), st0 * 64, a_full)
        if tid <= ns:
            soff[tid] = tbl[2 * p * kt + st0 + tid]
            soff[132 + tid] = tbl[(2 * p + 1) * kt + st0 + tid]
        cute.arch.sync_threads()
        bkzc_do("barrier.cluster.arrive.relaxed.aligned;", "~{memory}")
        if tid >= 256:
            if tid == 256:
                desc = tm.addr()
                for i in range(1, ns):
                    s = i % cs
                    if i >= cs:
                        bkzc_wait(a_empty + 8 * s, ((i // cs) - 1) & 1)
                    a0 = soff[i]
                    a1 = soff[132 + i]
                    n0 = soff[i + 1] - a0
                    n1 = soff[132 + i + 1] - a1
                    bkzc_do("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r,~{memory}", a_full + 8 * s,
                            n0 + n1 + 128 * 128)
                    bkzc_do("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
                            "r,l,r,r,~{memory}", base + s * self.slot, (w.iterator + a0).toint(), n0, a_full + 8 * s)
                    bkzc_do("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
                            "r,l,r,r,~{memory}", base + s * self.slot + 8192, (w.iterator + a1).toint(), n1,
                            a_full + 8 * s)
                    bkzc_tma(base + s * self.slot + 2 * 8192, desc, (st0 + i) * 64, a_full + 8 * s)
        else:
            g = cute.arch.make_warp_uniform(tid // 128)
            t = tid % 128
            acc = cute.make_rmem_tensor(cute.make_layout(64), cutlass.Float32)
            acc.fill(0.0)
            fa = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Uint32)
            fb = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Uint32)
            so = cute.make_tensor(soff.iterator + g * 132, cute.make_layout(132))
            a_ring = cutlass.Uint32(base + g * 8192)
            ua_full, ua_empty = cutlass.Uint32(a_full), cutlass.Uint32(a_empty)
            o_hdr = bkzc_pin(cutlass.Uint32((t // 32) * 16 + (t % 32) // 4))
            o_s = bkzc_pin(cutlass.Uint32(64 + 32 * t))
            o_n = bkzc_pin(cutlass.Uint32(64 + 4096 + 16 * t))
            o_raw = bkzc_pin(cutlass.Uint32(6208 + 4 * (t % 4)))
            o_rawbox = bkzc_pin(cutlass.Uint32(64 * t))
            d0 = cutlass.Uint32(((base + 2 * 8192) & 0x3FFFF) >> 4) | cutlass.Uint32(1 << 16)
            dhi = cutlass.Uint32(0x40000040)
            self.decode(0, fa, a_ring, ua_full, so[1] - so[0], o_hdr, o_s, o_n, o_raw, o_rawbox)
            self.issue(0, fa, acc, d0, dhi)
            for pi in range((ns - 1) // 2):
                i = 1 + 2 * pi
                self.step(i, fb, fa, acc, ns, t, so, a_ring, ua_full, ua_empty, d0, dhi, o_hdr, o_s, o_n, o_raw, o_rawbox)
                self.step(i + 1, fa, fb, acc, ns, t, so, a_ring, ua_full, ua_empty, d0, dhi, o_hdr, o_s, o_n, o_raw,
                          o_rawbox)
            i = 1 + 2 * ((ns - 1) // 2)
            if i < ns:
                self.decode(i, fb, a_ring, ua_full, so[i + 1] - so[i], o_hdr, o_s, o_n, o_raw, o_rawbox)
                self.issue(i, fb, acc, d0, dhi)
            cute.nvgpu.warpgroup.wait_group(0)
            for q in cutlass.range_constexpr(64):
                acc[q] = bkzc_keep(acc[q])
            bkzc_do("bar.sync 1, 256;", "~{memory}")
            bkzc_do("barrier.cluster.wait.acquire.aligned;", "~{memory}")
            a_recv = cutlass.Uint32(base + self.o_recv)
            if g != ks:
                rdst = bkzc_u32("mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", a_recv + t * 16, 1 - ks)
                rb = bkzc_u32("mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", cutlass.Uint32(a_rbar), 1 - ks)
                for j4 in cutlass.range_constexpr(16):
                    bkzc_do("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$1, $2, $3, $4}, [$5];",
                            "r,f,f,f,f,r,~{memory}", rdst + j4 * 2048, acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2],
                            acc[4 * j4 + 3], rb)
            else:
                bkzc_wait_cluster(cutlass.Uint32(a_rbar), 0)
                for j4 in cutlass.range_constexpr(16):
                    v = bkzc_lds_f4(a_recv + (j4 * 128 + t) * 16)
                    for u in cutlass.range_constexpr(4):
                        acc[4 * j4 + u] = acc[4 * j4 + u] + v[u]
                wq = t // 32
                l = t % 32
                ost = cute.make_tensor(cute.recast_ptr(smem, dtype=cutlass.BFloat16), cute.make_layout(2 * 128 * 72))
                for j in cutlass.range_constexpr(16):
                    for q in cutlass.range_constexpr(4):
                        ost[g * (128 * 72) + (8 * j + 2 * (l % 4) + (q & 1)) * 72 + 16 * wq + l // 4 + 8 * (q >> 1)] = \
                            acc[4 * j + q].to(cutlass.BFloat16)
                bkzc_do("bar.sync 2, 128;", "~{memory}")
                a_ost = cutlass.Uint32(base + g * 128 * 144)
                for it in cutlass.range_constexpr(8):
                    e = t + it * 128
                    tok = e // 8
                    dst = (y.iterator + tok * self.n + p * 128 + g * 64 + (e % 8) * 8).toint()
                    bkzc_do("{ .reg .b32 a, b, c, d; ld.shared.v4.b32 {a, b, c, d}, [$0]; "
                            "st.global.v4.b32 [$1], {a, b, c, d}; }", "r,l,~{memory}", a_ost + tok * 144 + (e % 8) * 16,
                            dst)


def unpooler_m128_operands(m, n, k):
    return unpooler_m128_Bkm(m, n, k, 6), n * k * 2 + 16384, (n // 64) * (k // 64) + 1, (n // 128) * 2 * 2


def build_unpooler_m128(weight, m=None, n=None, k=None):
    n, k = bkzc_NK["unpooler"]
    op, wlen, tlen, nfirst = unpooler_m128_operands(128, n, k)
    buf, off = bkzc_encode(weight[:n].contiguous(), 1)
    kt = k // 64
    oc = off.cpu()
    first = [int(oc[t]) for p in range(n // 128) for ks in range(2)
             for t in ((2 * p) * kt + ks * kt // 2, (2 * p + 1) * kt + ks * kt // 2)]
    wp = torch.zeros(wlen, dtype=torch.uint8, device=weight.device)
    wp[:buf.numel()] = buf
    tbl = off.to(torch.int32).contiguous()
    fn = bkzc_compile(op, wlen, tlen, nfirst)
    wt, tt = from_dlpack(wp, assumed_align=16), from_dlpack(tbl, assumed_align=16)

    def runner(x):
        y = torch.empty((128, n), dtype=torch.bfloat16, device=x.device)
        fn(wt, tt, bkzc_tmap(x, 128), from_dlpack(y, assumed_align=16), first,
           cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner.keep = (wp, tbl, op)
    runner.packed_bytes = buf.numel() - 16384
    return runner




# ===== BEGIN B_router_m001 =====
# Router m1: a CuTe DSL port of vjeux's rgemv_kernel from okc-2026 muse_bf16_proj.py (https://github.com/vjeux/okc-2026,
# commit f35a41e, Apache License 2.0, Copyright the original author). Changed: rewritten in CuTe DSL with inline PTX,
# one row per CTA and all loads in flight; loads, FMA order and reductions as in the original.
from cutlass.base_dsl import dsl_user_op as router_m001_op
from cutlass._mlir import ir as router_m001_ir
from cutlass._mlir.dialects import llvm as router_m001_llvm


@router_m001_op
def router_m001_ld4(ptr, ty, *, loc=None, ip=None):
    t, c, op = ('f32', 'f', 'ld.global.nc.v4.f32') if ty is cutlass.Float32 else ('i32', 'r', 'ld.global.nc.v4.u32')
    res = router_m001_llvm.inline_asm(router_m001_ir.Type.parse(f'!llvm.struct<({t},{t},{t},{t})>'), [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)], op + ' {$0,$1,$2,$3}, [$4];', f'={c},={c},={c},={c},l', has_side_effects=True, loc=loc, ip=ip)
    return tuple(ty(router_m001_llvm.extractvalue(ty.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4))


@router_m001_op
def router_m001_fma(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(router_m001_llvm.inline_asm(cutlass.Float32.mlir_type, [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c)], 'fma.rn.f32 $0, $1, $2, $3;', '=f,f,f,f', loc=loc, ip=ip))


@router_m001_op
def router_m001_f32(u, *, loc=None, ip=None):
    return cutlass.Float32(router_m001_llvm.bitcast(cutlass.Float32.mlir_type, cutlass.Uint32(u).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


class router_m001_Rgemv:

    def __init__(self, n, k):
        self.n, self.k = (n, k)

    @cute.jit
    def __call__(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        self.kernel(w, x, y).launch(grid=(self.n, 1, 1), block=(256, 1, 1), min_blocks_per_mp=1,
                                    max_number_threads=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        span = self.k // 4
        wv = []
        for j in cutlass.range_constexpr(4):
            for h in cutlass.range_constexpr(2):
                wv.append(router_m001_ld4(w.iterator + row * self.k + j * span + tid * 8 + 4 * h, cutlass.Float32))
        xv = []
        for j in cutlass.range_constexpr(4):
            xv.append(router_m001_ld4(x.iterator + j * span + tid * 8, cutlass.Uint32))
        acc = cutlass.Float32(0.0)
        for j in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(8):
                u = xv[j][e // 2]
                xf = router_m001_f32(u << 16) if e % 2 == 0 else router_m001_f32(u & cutlass.Uint32(0xFFFF0000))
                acc = router_m001_fma(wv[2 * j + e // 4][e % 4], xf, acc)
        for o in cutlass.range_constexpr(5):
            acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=16 >> o)
        red = utils.SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_layout(8))
        if tid % 32 == 0:
            red[tid // 32] = acc
        cute.arch.sync_threads()
        if tid == 0:
            v = cutlass.Float32(0.0)
            for q in cutlass.range_constexpr(8):
                v = v + red[q]
            y[0, row] = v


def build_router_m001(weight, m=None, n=None, k=None):
    m = 1 if m is None else int(m)
    n = 256 if n is None else int(n)
    k = 8192 if k is None else int(k)
    if m != 1 or n != weight.shape[0] or k != weight.shape[1] or k % 2048:
        raise ValueError('router m1: m 1, the whole weight, k a multiple of 2048')
    if weight.dtype != torch.float32 or not weight.is_cuda:
        raise ValueError('router weights must be CUDA FP32')
    w = weight.contiguous()
    cw = from_dlpack(w, assumed_align=16)
    sx = torch.empty((m, k), dtype=torch.bfloat16, device=w.device)
    sy = torch.empty((m, n), dtype=torch.float32, device=w.device)
    fn = cute.compile(router_m001_Rgemv(n, k), cw, from_dlpack(sx, assumed_align=16), from_dlpack(sy, assumed_align=16), make_fake_stream())

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != w.device:
            raise ValueError('router m1: activation shape/dtype/device mismatch')
        y = torch.empty((m, n), dtype=torch.float32, device=x.device)
        fn(cw, from_dlpack(x.contiguous(), assumed_align=16), from_dlpack(y, assumed_align=16), cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    return runner




from cutlass.base_dsl import dsl_user_op as router_rk8_op
from cutlass._mlir import ir as router_rk8_ir
from cutlass._mlir.dialects import llvm as router_rk8_llvm

router_rk8_CFG = {8: 1, 16: 2}


@router_rk8_op
def router_rk8_asm(asm, cons, ins, n=0, ty=cutlass.Uint32, side=True, *, loc=None, ip=None):
    vals = [v.ir_value(loc=loc, ip=ip) for v in ins]
    if n == 0:
        router_rk8_llvm.inline_asm(None, vals, asm, cons, has_side_effects=True, loc=loc, ip=ip)
        return None
    st = ty.mlir_type if n == 1 else router_rk8_ir.Type.parse('!llvm.struct<(' + ','.join([str(ty.mlir_type)] * n) + ')>')
    res = router_rk8_llvm.inline_asm(st, vals, asm, cons, has_side_effects=side, loc=loc, ip=ip)
    if n == 1:
        return ty(res)
    return tuple(ty(router_rk8_llvm.extractvalue(ty.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(n))


def router_rk8_ld(ptr):
    return router_rk8_asm('ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', [ptr.toint()], 4)


def router_rk8_lds(addr):
    return router_rk8_asm('ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,r', [addr], 4)


def router_rk8_bulk(dst, src, nbytes, bar):
    router_rk8_asm('cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];',
                   'r,l,r,r,~{memory}', [dst, src.toint(), cutlass.Int32(nbytes), bar])


def router_rk8_wait(bar, parity):
    router_rk8_asm('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra W${:uid}; }',
                   'r,r,~{memory}', [bar, cutlass.Int32(parity)])


def router_rk8_mma(a0, a1, a2, a3, b0, b1, c):
    return router_rk8_asm('mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};',
                          '=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3', [a0, a1, a2, a3, b0, b1, *c], 4, cutlass.Float32)


def router_rk8_add(a, b):
    return router_rk8_asm('add.ftz.f32 $0, $1, $2;', '=f,f,f', [a, b], 1, cutlass.Float32, False)


def router_rk8_mapa(addr, rank):
    return router_rk8_asm('mapa.shared::cluster.u32 $0, $1, $2;', '=r,r,r', [addr, rank], 1, cutlass.Int32)


class router_rk8_Mma:

    def __init__(self, m, nt):
        self.m, self.nt = m, nt
        self.tok = 8 * nt
        self.p = 20
        self.q = (self.tok * 16 + 7) // 8
        self.part = 65536
        self.inbox = self.part + 16 * self.tok * self.p * 4
        self.bar = (self.inbox + 8 * self.q * 4 + 7) // 8 * 8
        self.nel = m * 16
        assert m == self.tok and self.nel % 8 == 0 and self.nel <= 512

    @cute.jit
    def __call__(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        self.kernel(w, x, y).launch(grid=(1, 16, 8), block=(512, 1, 1), cluster=(1, 1, 8), smem=self.bar + 40,
                                    min_blocks_per_mp=2, stream=stream)

    @cute.kernel
    def kernel(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        _, rt, ks = cute.arch.block_idx()
        wk, lane = tid // 32, tid % 32
        g, t = lane // 4, lane % 4
        me = router_rk8_asm('mov.u32 $0, %cluster_ctarank;', '=r', [], 1, cutlass.Int32)
        sm = cute.arch.get_dyn_smem(cutlass.Float32, alignment=128)
        base = sm.toint()
        part = cute.make_tensor(sm + self.part // 4, cute.make_layout(16 * self.tok * self.p))
        inbox = cute.make_tensor(sm + self.inbox // 4, cute.make_layout(8 * self.q))
        bar = base + self.bar
        if tid == 0:
            for c in cutlass.range_constexpr(5):
                router_rk8_asm('mbarrier.init.shared::cta.b64 [$0], $1;', 'r,r', [bar + 8 * c, cutlass.Int32(1)])
            router_rk8_asm('fence.mbarrier_init.release.cluster;', '~{memory}', [])
            src = w.iterator + (rt * 256 + ks * 32) * 2048
            for c in cutlass.range_constexpr(4):
                router_rk8_asm('mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;', 'r,r,~{memory}', [bar + 8 * c, cutlass.Int32(16384)])
                router_rk8_bulk(base + c * 16384, src + c * 16384, 16384, bar + 8 * c)
            router_rk8_asm('mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;', 'r,r,~{memory}', [bar + 32, cutlass.Int32(self.nel * 4)])
        s0 = (ks * 16 + wk) * 2
        b = []
        for j in cutlass.range_constexpr(self.nt):
            xp = x.iterator + (j * 8 + g) * 8192 + s0 * 32 + 8 * t
            b.append([router_rk8_ld(xp + s * 32) for s in range(2)])
        router_rk8_asm('barrier.cluster.arrive.relaxed.aligned;', '~{memory}', [])
        router_rk8_asm('barrier.cluster.wait.acquire.aligned;', '~{memory}', [])
        router_rk8_wait(bar + 8 * (wk // 4), 0)
        acc = [[cutlass.Float32(0.0)] * 4 for _ in range(self.nt)]
        for s in cutlass.range_constexpr(2):
            u = base + wk * 4096 + s * 2048 + lane * 16
            h0, h1 = router_rk8_lds(u), router_rk8_lds(u + 512)
            o0, o1 = router_rk8_lds(u + 1024), router_rk8_lds(u + 1536)
            for j in cutlass.range_constexpr(self.nt):
                xb = b[j][s]
                acc[j] = router_rk8_mma(h0[0], h1[0], h0[1], h1[1], xb[0], xb[1], acc[j])
                acc[j] = router_rk8_mma(h0[2], h1[2], h0[3], h1[3], xb[2], xb[3], acc[j])
                acc[j] = router_rk8_mma(o0[0], o1[0], o0[1], o1[1], xb[0], xb[1], acc[j])
                acc[j] = router_rk8_mma(o0[2], o1[2], o0[3], o1[3], xb[2], xb[3], acc[j])
        for j in cutlass.range_constexpr(self.nt):
            for r in cutlass.range_constexpr(4):
                part[wk * self.tok * self.p + (j * 8 + 2 * t + r % 2) * self.p + g + 8 * (r // 2)] = acc[j][r]
        cute.arch.sync_threads()
        if tid < self.nel:
            idx = tid // 16 * self.p + tid % 16
            v = part[idx]
            for q in cutlass.range_constexpr(1, 16):
                v = router_rk8_add(v, part[q * self.tok * self.p + idx])
            dst = tid % 8
            router_rk8_asm('st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [$0], $1, [$2];', 'r,f,r,~{memory}',
                           [router_rk8_mapa(base + self.inbox + (me * self.q + tid // 8) * 4, dst), v, router_rk8_mapa(bar + 32, dst)])
        router_rk8_wait(bar + 32, 0)
        if tid * 8 + me < self.nel:
            v = inbox[tid]
            for q in cutlass.range_constexpr(1, 8):
                v = router_rk8_add(v, inbox[q * self.q + tid])
            e = tid * 8 + me
            y[e // 16, rt * 16 + e % 16] = v


def router_rk8_pack(w: torch.Tensor) -> torch.Tensor:
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    n, k = w.shape
    return torch.cat([t.view(n // 16, 2, 8, k // 32, 4, 8).permute(0, 3, 1, 2, 4, 5).reshape(n // 16, k // 32, 512)
                      for t in (hi, lo)], dim=2).contiguous().view(torch.uint8).view(-1)


def router_rk8_build(weight, mm, m, n, k):
    m = mm if m is None else int(m)
    n = 256 if n is None else int(n)
    k = 8192 if k is None else int(k)
    if m != mm or (n, k) != (256, 8192) or tuple(weight.shape) != (n, k):
        raise ValueError(f'router m{mm}: m {mm}, the whole [256, 8192] weight')
    if weight.dtype != torch.float32 or not weight.is_cuda:
        raise ValueError('router weights must be CUDA FP32')
    h8 = router_rk8_pack(weight.contiguous())
    cw = from_dlpack(h8, assumed_align=16)
    sx = torch.empty((m, k), dtype=torch.bfloat16, device=h8.device)
    sy = torch.empty((m, n), dtype=torch.float32, device=h8.device)
    fn = cute.compile(router_rk8_Mma(m, router_rk8_CFG[m]), cw, from_dlpack(sx, assumed_align=16), from_dlpack(sy, assumed_align=16), make_fake_stream())

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != h8.device:
            raise ValueError('router rk8: activation shape/dtype/device mismatch')
        y = torch.empty((m, n), dtype=torch.float32, device=x.device)
        fn(cw, from_dlpack(x.contiguous(), assumed_align=16), from_dlpack(y, assumed_align=16), cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    return runner


def build_router_m008(weight, m=None, n=None, k=None):
    return router_rk8_build(weight, 8, m, n, k)


def build_router_m016(weight, m=None, n=None, k=None):
    return router_rk8_build(weight, 16, m, n, k)




from cutlass.base_dsl import dsl_user_op as router_rz_op
from cutlass._mlir import ir as router_rz_ir
from cutlass._mlir.dialects import llvm as router_rz_llvm
from cutlass.cute.nvgpu import cpasync as router_rz_cpasync
import cutlass.utils.hopper_helpers as router_rz_hopper
import cutlass._mlir.dialects.cute_nvgpu as router_rz_cnv

router_rz_CFG = {32: (16, 10, 1, 13, 0, False), 128: (32, 5, 2, 8, 3, True), 256: (64, 8, 1, 8, 6, True)}


def router_rz_asm(asm, cons, vals, res=(), loc=None, ip=None):
    ins = [v.ir_value(loc=loc, ip=ip) for v in vals]
    if not res:
        router_rz_llvm.inline_asm(None, ins, asm, cons, has_side_effects=True, loc=loc, ip=ip)
        return None
    if len(res) == 1:
        return res[0](router_rz_llvm.inline_asm(res[0].mlir_type, ins, asm, cons, has_side_effects=True, loc=loc, ip=ip))
    st = router_rz_ir.Type.parse('!llvm.struct<(' + ','.join(str(t.mlir_type) for t in res) + ')>')
    r = router_rz_llvm.inline_asm(st, ins, asm, cons, has_side_effects=True, loc=loc, ip=ip)
    return tuple(t(router_rz_llvm.extractvalue(t.mlir_type, r, [i], loc=loc, ip=ip)) for i, t in enumerate(res))


@router_rz_op
def router_rz_u32(p, *, loc=None, ip=None):
    return cutlass.Uint32(p.toint(loc=loc, ip=ip))


@router_rz_op
def router_rz_ptx(asm, *, loc=None, ip=None):
    router_rz_asm(asm, '~{memory}', [], loc=loc, ip=ip)


@router_rz_op
def router_rz_prefetch(desc, *, loc=None, ip=None):
    router_rz_asm('prefetch.tensormap [$0];', 'l,~{memory}', [desc], loc=loc, ip=ip)


@router_rz_op
def router_rz_init(bar, count, *, loc=None, ip=None):
    router_rz_asm('mbarrier.init.shared::cta.b64 [$0], $1;', 'r,r', [router_rz_u32(bar), cutlass.Int32(count)], loc=loc, ip=ip)


@router_rz_op
def router_rz_expect_tx(bar, nbytes, *, loc=None, ip=None):
    router_rz_asm('mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;', 'r,r,~{memory}', [router_rz_u32(bar), cutlass.Int32(nbytes)], loc=loc, ip=ip)


@router_rz_op
def router_rz_arrive(bar, *, loc=None, ip=None):
    router_rz_asm('mbarrier.arrive.shared::cta.b64 _, [$0];', 'r,~{memory}', [router_rz_u32(bar)], loc=loc, ip=ip)


@router_rz_op
def router_rz_wait(addr, phase, *, loc=None, ip=None):
    router_rz_asm('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra W${:uid}; }', 'r,r,~{memory}', [cutlass.Uint32(addr), cutlass.Uint32(phase)], loc=loc, ip=ip)


@router_rz_op
def router_rz_bulk(dst, src, nbytes, bar, *, loc=None, ip=None):
    router_rz_asm('cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];', 'r,l,r,r,~{memory}', [router_rz_u32(dst), src.toint(loc=loc, ip=ip), cutlass.Int32(nbytes), router_rz_u32(bar)], loc=loc, ip=ip)


@router_rz_op
def router_rz_tma(dst, desc, c0, c1, bar, *, loc=None, ip=None):
    router_rz_asm('cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3}], [$4];', 'r,l,r,r,r,~{memory}', [router_rz_u32(dst), desc, cutlass.Int32(c0), cutlass.Int32(c1), router_rz_u32(bar)], loc=loc, ip=ip)


def router_rz_tma_desc(atom, bar):
    p = router_rz_cnv.get_tma_desc_addr(router_rz_ir.Type.parse('!cute.ptr<!cute_nvgpu.tma_descriptor_tiled, generic, align<64>>'), atom._trait.unpack(tma_bar_ptr=bar))
    return cutlass.Int64(router_rz_cnv.cast_tma_desc_to_integer(router_rz_ir.IntegerType.get_signless(64), p.value))


@router_rz_op
def router_rz_wgmma(da, db, scale_d, acc, *, loc=None, ip=None):
    n = len(acc)
    d = '{' + ','.join(f'${i}' for i in range(n)) + '}'
    asm = f'{{ .reg .pred p; setp.ne.b32 p, ${n + 2}, 0; wgmma.mma_async.sync.aligned.m64n{2 * n}k16.f32.bf16.bf16 {d}, ${n}, ${n + 1}, p, 1, 1, 0, 0; }}'
    cons = ','.join(['=f'] * n + ['l', 'l', 'r'] + [str(i) for i in range(n)])
    return router_rz_asm(asm, cons, [cutlass.Uint64(da), cutlass.Uint64(db), cutlass.Int32(scale_d), *acc], (cutlass.Float32,) * n, loc=loc, ip=ip)


@router_rz_op
def router_rz_keep(v, *, loc=None, ip=None):
    return router_rz_asm('', '=f,0,~{memory}', [v], (cutlass.Float32,), loc=loc, ip=ip)


@router_rz_op
def router_rz_atom_add(p, v, *, loc=None, ip=None):
    return router_rz_asm('atom.global.add.u32 $0, [$1], $2;', '=r,l,r,~{memory}', [p.toint(loc=loc, ip=ip), cutlass.Int32(v)], (cutlass.Int32,), loc=loc, ip=ip)


@router_rz_op
def router_rz_spin(p, gen, *, loc=None, ip=None):
    router_rz_asm('{ .reg .pred p; .reg .b32 v; S${:uid}: ld.acquire.gpu.global.b32 v, [$0]; setp.le.s32 p, v, $1; @p bra S${:uid}; }', 'l,r,~{memory}', [p.toint(loc=loc, ip=ip), cutlass.Int32(gen)], loc=loc, ip=ip)


@router_rz_op
def router_rz_zero4(p, *, loc=None, ip=None):
    router_rz_asm('st.global.v4.f32 [$0], {$1, $1, $1, $1};', 'l,f,~{memory}', [p.toint(loc=loc, ip=ip), cutlass.Float32(0.0)], loc=loc, ip=ip)


@router_rz_op
def router_rz_lds4(p, *, loc=None, ip=None):
    return router_rz_asm('ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];', '=f,=f,=f,=f,r', [router_rz_u32(p)], (cutlass.Float32,) * 4, loc=loc, ip=ip)


@router_rz_op
def router_rz_red4(p, v, *, loc=None, ip=None):
    router_rz_asm('red.global.add.v4.f32 [$0], {$1, $2, $3, $4};', 'l,f,f,f,f,~{memory}', [p.toint(loc=loc, ip=ip), *v], loc=loc, ip=ip)


def router_rz_desc(p):
    a = p.toint().to(cutlass.Uint64)
    return (a & 262143) >> 4 | cutlass.Uint64(1) << 16 | cutlass.Uint64(64) << 32 | cutlass.Uint64(1) << 62


class router_rz_Gemm:

    def __init__(self, m, cfg):
        self.m = m
        self.bn, self.s, self.kc, self.split, self.d, self.lean = cfg
        self.kt = 8192 // 64
        self.wstage = self.kc * 16384
        self.xb = self.bn * 128
        self.stage = self.wstage + self.kc * self.xb
        self.tiles = (m + self.bn - 1) // self.bn
        self.bars = max(self.s * self.stage, self.bn * 68 * 4)
        self.smem = self.bars + 2 * self.s * 8

    @cute.jit
    def __call__(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor, tcnt: cute.Tensor, stream: cuda.CUstream):
        sl = cute.tile_to_shape(router_rz_hopper.make_smem_layout_atom(router_rz_hopper.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR, cutlass.BFloat16, 64), cutlass.BFloat16), (self.bn, 64), (0, 1))
        atom = router_rz_cpasync.make_tiled_tma_atom(router_rz_cpasync.CopyBulkTensorTileG2SOp(), x, sl, (self.bn, 64)).atom
        self.kernel(w, atom, y, tcnt).launch(grid=(self.tiles, 4, self.split), block=(256, 1, 1), smem=self.smem, min_blocks_per_mp=1, stream=stream)

    @cute.kernel
    def kernel(self, w: cute.Tensor, atom: cute.CopyAtom, y: cute.Tensor, tcnt: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        tb, rt, ks = cute.arch.block_idx()
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        full = cute.recast_ptr(sm + self.bars, dtype=cutlass.Uint64)
        empty = full + self.s
        ktc = self.kt // self.kc
        kt0 = ks * ktc // self.split * self.kc
        nst = (ks + 1) * ktc // self.split - ks * ktc // self.split
        ntok = cutlass.min(self.m - tb * self.bn, self.bn)
        if tid == 0:
            router_rz_prefetch(router_rz_tma_desc(atom, full))
            for s in cutlass.range_constexpr(self.s):
                router_rz_init(full + s, 1)
                router_rz_init(empty + s, 1)
            router_rz_ptx('fence.mbarrier_init.release.cluster;')
        cute.arch.sync_threads()
        if tid < 128:
            if tid == 0:
                desc = router_rz_tma_desc(atom, full)
                for i in range(nst):
                    s = i % self.s
                    if i >= self.s:
                        router_rz_wait(router_rz_u32(empty + s), (i // self.s - 1) & 1)
                    if cutlass.const_expr(self.d > 0):
                        if i >= self.d:
                            router_rz_wait(router_rz_u32(full + (i - self.d) % self.s), (i - self.d) // self.s & 1)
                    kt = kt0 + i * self.kc
                    st = sm + s * self.stage
                    router_rz_expect_tx(full + s, self.stage)
                    router_rz_bulk(st, w.iterator + (rt * self.kt + kt) * 16384, self.wstage, full + s)
                    for kk in cutlass.range_constexpr(self.kc):
                        router_rz_tma(st + self.wstage + kk * self.xb, desc, (kt + kk) * 64, tb * self.bn, full + s)
            elif tid >= 32:
                t = tid - 32
                tc = tcnt.iterator + 2 * (rt * self.tiles + tb)
                gen = cutlass.Int32(0)
                if t == 0:
                    gen = router_rz_atom_add(tc, 1) // self.split
                if ks == 0:
                    for e in range(t, ntok * 16, 96):
                        router_rz_zero4(y.iterator + (tb * self.bn + e // 16) * 256 + rt * 64 + 4 * (e % 16))
                    router_rz_ptx('membar.gl;')
                    router_rz_ptx('bar.sync 2, 96;')
                    if t == 0:
                        router_rz_atom_add(tc + 1, 1)
                if t == 0:
                    router_rz_spin(tc + 1, gen)
                if tid < 64:
                    router_rz_ptx('bar.warp.sync -1;')
                    router_rz_ptx('bar.arrive 3, 160;')
        else:
            nacc = self.bn // 2
            acc = cute.make_rmem_tensor(cute.make_layout(nacc), cutlass.Float32)
            a_full = router_rz_u32(full)
            d0 = (router_rz_u32(sm) & 262143) >> 4 | 65536
            hi = cutlass.Uint64(1073741888) << 32
            s = cutlass.Int32(0)
            ph = cutlass.Int32(0)
            sprev = cutlass.Int32(0)
            for i in range(nst):
                if cutlass.const_expr(self.lean):
                    router_rz_wait(a_full + 8 * s, ph)
                else:
                    s = i % self.s
                    router_rz_wait(router_rz_u32(full + s), i // self.s & 1)
                for q in cutlass.range_constexpr(nacc):
                    acc[q] = router_rz_keep(acc[q])
                router_rz_ptx('wgmma.fence.sync.aligned;')
                for kk in cutlass.range_constexpr(self.kc):
                    if cutlass.const_expr(self.lean):
                        dst = d0 + cutlass.Uint32(s * self.stage >> 4)
                        da = dst + kk * 16384 // 16
                        db = dst + (self.wstage + kk * self.xb) // 16
                    else:
                        st = sm + s * self.stage
                        da = router_rz_desc(st + kk * 16384)
                        db = router_rz_desc(st + self.wstage + kk * self.xb)
                    for k in cutlass.range_constexpr(4):
                        scale = 1
                        if cutlass.const_expr(kk == 0 and k == 0):
                            scale = cutlass.Int32(i > 0)
                        for h in cutlass.range_constexpr(2):
                            if cutlass.const_expr(self.lean):
                                v = router_rz_wgmma(hi | (da + 512 * h + 2 * k).to(cutlass.Uint64), hi | (db + 2 * k).to(cutlass.Uint64), scale if h == 0 else 1, tuple(acc[q] for q in range(nacc)))
                            else:
                                v = router_rz_wgmma(da + 512 * h + 2 * k, db + 2 * k, scale if h == 0 else 1, tuple(acc[q] for q in range(nacc)))
                            for q in cutlass.range_constexpr(nacc):
                                acc[q] = v[q]
                router_rz_ptx('wgmma.commit_group.sync.aligned;')
                for q in cutlass.range_constexpr(nacc):
                    acc[q] = router_rz_keep(acc[q])
                router_rz_ptx('wgmma.wait_group.sync.aligned 1;')
                for q in cutlass.range_constexpr(nacc):
                    acc[q] = router_rz_keep(acc[q])
                if i > 0 and i - 1 + self.s < nst and tid % 128 == 0:
                    if cutlass.const_expr(self.lean):
                        router_rz_arrive(empty + sprev)
                    else:
                        router_rz_arrive(empty + (i - 1) % self.s)
                if cutlass.const_expr(self.lean):
                    sprev = s
                    s = s + 1
                    if s == self.s:
                        s = cutlass.Int32(0)
                        ph = ph ^ 1
            router_rz_ptx('wgmma.wait_group.sync.aligned 0;')
            for q in cutlass.range_constexpr(nacc):
                acc[q] = router_rz_keep(acc[q])
            router_rz_ptx('bar.sync 1, 128;')
            part = cute.make_tensor(cute.recast_ptr(sm, dtype=cutlass.Float32), cute.make_layout(self.bn * 68))
            t = tid % 128
            l = t % 32
            row = 16 * (t // 32) + l // 4
            for j in cutlass.range_constexpr(self.bn // 8):
                for q in cutlass.range_constexpr(4):
                    part[(8 * j + 2 * (l % 4) + q % 2) * 68 + row + 8 * (q // 2)] = acc[4 * j + q]
            router_rz_ptx('bar.sync 1, 128;')
            router_rz_ptx('bar.sync 3, 160;')
            for e in range(tid - 128, ntok * 16, 128):
                tok = e // 16
                r = 4 * (e % 16)
                router_rz_red4(y.iterator + (tb * self.bn + tok) * 256 + rt * 64 + r, router_rz_lds4(part.iterator + tok * 68 + r))


def router_rz_pack_bk(w):
    n, k = w.shape
    t = w.view(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    c = torch.arange(8, device=w.device)
    return t[:, :, r[:, None], c[None, :] ^ (r[:, None] & 7)].contiguous().view(n, k)


def router_rz_pack(weight):
    hi = weight.to(torch.bfloat16)
    lo = (weight - hi.float()).to(torch.bfloat16)
    n, k = hi.shape
    return torch.stack((router_rz_pack_bk(hi).view(n // 64, k // 64, 4096), router_rz_pack_bk(lo).view(n // 64, k // 64, 4096)), dim=2).contiguous()


def router_rz_fakes(m, tiles):
    f = cute.runtime.make_fake_tensor
    return (f(cutlass.Uint8, (256 * 8192 * 4,), stride=(1,), assumed_align=16), f(cutlass.BFloat16, (m, 8192), stride=(8192, 1), assumed_align=16), f(cutlass.Float32, (m, 256), stride=(256, 1), assumed_align=16), f(cutlass.Int32, (2 * tiles * 4,), stride=(1,), assumed_align=16), make_fake_stream())


def router_rz_build(weight, mm, m, n, k):
    m, n, k = mm if m is None else int(m), 256 if n is None else int(n), 8192 if k is None else int(k)
    if (m, n, k) != (mm, 256, 8192) or weight.dtype != torch.float32 or not weight.is_cuda or tuple(weight.shape) != (n, k):
        raise ValueError(f'router m{mm}: the CUDA FP32 [256, 8192] router weight at m {mm}')
    op = router_rz_Gemm(m, router_rz_CFG[m])
    if op.tiles * 4 * op.split > torch.cuda.get_device_properties(weight.device).multi_processor_count:
        raise ValueError(f'router m{m}: the split-K grid must be co-resident')
    wp = router_rz_pack(weight.contiguous()).view(-1).view(torch.uint8)
    tc = torch.zeros(2 * op.tiles * 4, dtype=torch.int32, device=weight.device)
    cw, ct = from_dlpack(wp, assumed_align=16), from_dlpack(tc, assumed_align=16)
    x0 = torch.empty((m, k), dtype=torch.bfloat16, device=weight.device)
    y0 = torch.empty((m, n), dtype=torch.float32, device=weight.device)
    fn = cute.compile(op, cw, from_dlpack(x0, assumed_align=16), from_dlpack(y0, assumed_align=16), ct, make_fake_stream())

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != wp.device:
            raise ValueError(f'router m{m}: activation shape/dtype/device mismatch')
        y = torch.empty((m, n), dtype=torch.float32, device=x.device)
        fn(cw, from_dlpack(x.contiguous(), assumed_align=16), from_dlpack(y, assumed_align=16), ct, cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner.state = (wp, tc)
    return runner


def build_router_m032(weight, m=None, n=None, k=None):
    return router_rz_build(weight, 32, m, n, k)


def build_router_m128(weight, m=None, n=None, k=None):
    return router_rz_build(weight, 128, m, n, k)


def build_router_m256(weight, m=None, n=None, k=None):
    return router_rz_build(weight, 256, m, n, k)




from cutlass.base_dsl import dsl_user_op as gc_op
from cutlass._mlir import ir as gc_ir
from cutlass._mlir.dialects import llvm as gc_llvm
from cutlass._mlir.dialects import nvvm as gc_nvvm
from cutlass.cute.nvgpu import cpasync as gc_cpasync
import cutlass.utils.hopper_helpers as gc_hopper
import cutlass._mlir.dialects.cute_nvgpu as gc_cnv


def gc_asm(asm, cons, *vals, res=None, loc=None, ip=None):
    ins = [v.ir_value(loc=loc, ip=ip) for v in vals]
    if res is None:
        gc_llvm.inline_asm(None, ins, asm, cons, has_side_effects=True, loc=loc, ip=ip)
        return None
    if len(res) == 1:
        return res[0](gc_llvm.inline_asm(res[0].mlir_type, ins, asm, cons, has_side_effects=True, loc=loc, ip=ip))
    st = gc_ir.Type.parse('!llvm.struct<(' + ','.join(str(t.mlir_type) for t in res) + ')>')
    r = gc_llvm.inline_asm(st, ins, asm, cons, has_side_effects=True, loc=loc, ip=ip)
    return tuple(t(gc_llvm.extractvalue(t.mlir_type, r, [i], loc=loc, ip=ip)) for i, t in enumerate(res))


def gc_u32(p, loc=None, ip=None):
    return cutlass.Uint32(p.toint(loc=loc, ip=ip))


@gc_op
def gc_wait(bar, phase, *, loc=None, ip=None):
    gc_asm('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra W${:uid}; }',
           'r,r,~{memory}', gc_u32(bar, loc, ip), cutlass.Uint32(phase), loc=loc, ip=ip)


@gc_op
def gc_bulk(dst, src, bar, nbytes, *, loc=None, ip=None):
    gc_nvvm.cp_async_bulk_shared_cluster_global(dst.to_llvm_ptr(loc=loc, ip=ip), src.to_llvm_ptr(loc=loc, ip=ip),
                                                bar.to_llvm_ptr(loc=loc, ip=ip),
                                                cutlass.Int32(nbytes).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)


@gc_op
def gc_keep(v, *, loc=None, ip=None):
    t = type(v)
    return gc_asm('', '=f,0' if t == cutlass.Float32 else '=r,0', v, res=(t,), loc=loc, ip=ip)


def gc_keep_all(acc, n):
    for i in range(n):
        acc[i] = gc_keep(acc[i])


@gc_op
def gc_wgmma_ss(da, db, acc, *, loc=None, ip=None):
    n = len(acc)
    d = '{' + ','.join('$' + str(i) for i in range(n)) + '}'
    asm = f'wgmma.mma_async.sync.aligned.m64n{2 * n}k16.f32.bf16.bf16 {d}, ${n}, ${n + 1}, 1, 1, 1, 0, 0;'
    cons = ','.join(['=f'] * n + ['l', 'l'] + [str(i) for i in range(n)])
    return gc_asm(asm, cons, cutlass.Uint64(da), cutlass.Uint64(db), *acc, res=(cutlass.Float32,) * n, loc=loc, ip=ip)


def gc_desc(p):
    a = p.toint().to(cutlass.Uint64)
    return (a & 262143) >> 4 | cutlass.Uint64(1) << 16 | cutlass.Uint64(64) << 32 | cutlass.Uint64(1) << 62


@gc_op
def gc_copy16(src, dst, *, loc=None, ip=None):
    gc_asm('{ .reg .b32 a,b,c,d; ld.shared.v4.b32 {a,b,c,d}, [$0]; st.global.v4.b32 [$1], {a,b,c,d}; }', 'r,l,~{memory}',
           gc_u32(src, loc, ip), dst.toint(loc=loc, ip=ip), loc=loc, ip=ip)


def gc_sw128_layout(rows):
    atom = gc_hopper.make_smem_layout_atom(gc_hopper.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR, cutlass.BFloat16, 64),
                                           cutlass.BFloat16)
    return cute.tile_to_shape(atom, (rows, 64), (0, 1))


def gc_tma_desc(atom, bar):
    p = gc_cnv.get_tma_desc_addr(gc_ir.Type.parse('!cute.ptr<!cute_nvgpu.tma_descriptor_tiled, generic, align<64>>'),
                                 atom._trait.unpack(tma_bar_ptr=bar))
    return cutlass.Int64(gc_cnv.cast_tma_desc_to_integer(gc_ir.IntegerType.get_signless(64), p.value))


@gc_op
def gc_tma2d(dst, desc, c0, c1, bar, *, loc=None, ip=None):
    gc_asm('cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3}], [$4];',
           'r,l,r,r,r,~{memory}', gc_u32(dst, loc, ip), desc, cutlass.Int32(c0), cutlass.Int32(c1), gc_u32(bar, loc, ip),
           loc=loc, ip=ip)


def gc_stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def gc_fake(dtype, shape, align=16):
    stride, s = [], 1
    for d in reversed(shape):
        stride.insert(0, s)
        s *= d
    return cute.runtime.make_fake_tensor(dtype, tuple(shape), stride=tuple(stride), assumed_align=align)


class o_m032_Resident:
    def __init__(self, m, n, k):
        self.m, self.n, self.k = m, n, k
        self.kt = k // 64
        self.xb = m * 128
        self.xs = self.kt * 8192
        self.os = self.xs + self.kt * self.xb
        self.bars = self.os + m * 144 + (-(m * 144)) % 1024
        self.smem = self.bars + 8 * self.kt // 2

    @cute.jit
    def __call__(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        sl = gc_sw128_layout(self.m)
        atom, tx = gc_cpasync.make_tiled_tma_atom(gc_cpasync.CopyBulkTensorTileG2SOp(), x, sl, (self.m, 64))
        self.kernel(w, atom, tx, sl, y).launch(grid=(self.n // 64, 1, 1), block=(128, 1, 1), smem=self.smem, stream=stream)

    @cute.kernel
    def kernel(self, w: cute.Tensor, atom: cute.CopyAtom, tx: cute.Tensor, sl: cute.ComposedLayout, y: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        bar = cute.recast_ptr(sm + self.bars, dtype=cutlass.Uint64)
        nb = self.kt // 2
        if tid == 0:
            for i in cutlass.range_constexpr(nb):
                cute.arch.mbarrier_init(bar + i, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if tid == 0:
            desc = gc_tma_desc(atom, bar)
            for i in cutlass.range_constexpr(nb):
                cute.arch.mbarrier_arrive_and_expect_tx(bar + i, 2 * (8192 + self.xb))
                gc_bulk(sm + i * 16384, w.iterator + b * (self.kt * 8192) + i * 16384, bar + i, 16384)
                for j in cutlass.range_constexpr(2):
                    gc_tma2d(sm + self.xs + (2 * i + j) * self.xb, desc, (2 * i + j) * 64, 0, bar + i)
        acc = cute.make_rmem_tensor(cute.make_layout(self.m // 2), cutlass.Float32)
        acc.fill(0.0)
        cute.nvgpu.warpgroup.fence()
        for i in cutlass.range_constexpr(nb):
            gc_wait(bar + i, 0)
            for j in cutlass.range_constexpr(2):
                kk = 2 * i + j
                da = gc_desc(sm + kk * 8192)
                db = gc_desc(sm + self.xs + kk * self.xb)
                for q in cutlass.range_constexpr(4):
                    v = gc_wgmma_ss(da + 2 * q, db + 2 * q, tuple(acc[r] for r in range(self.m // 2)))
                    for r in cutlass.range_constexpr(self.m // 2):
                        acc[r] = v[r]
                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(1)
        cute.nvgpu.warpgroup.wait_group(0)
        gc_keep_all(acc, self.m // 2)
        warp = tid // 32
        lane = tid % 32
        ost = cute.make_tensor(cute.recast_ptr(sm + self.os, dtype=cutlass.BFloat16), cute.make_layout(self.m * 72))
        for j in cutlass.range_constexpr(self.m // 8):
            for q in cutlass.range_constexpr(4):
                ost[(8 * j + 2 * (lane % 4) + q % 2) * 72 + 16 * warp + lane // 4 + 8 * (q // 2)] = acc[4 * j + q].to(cutlass.BFloat16)
        cute.arch.sync_threads()
        for z in range(tid, self.m * 8, 128):
            t = z // 8
            ch = z % 8
            gc_copy16(sm + self.os + t * 144 + ch * 16, y.iterator + t * self.n + b * 64 + ch * 8)


def o_m032_pack(w):
    n, k = w.shape
    t = w.view(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    c = torch.arange(8, device=w.device)
    return t[:, :, r[:, None], c[None, :] ^ (r[:, None] & 7)].contiguous().view(-1).view(torch.uint8)


def o_m032_build_bf16(weight, m=None, n=None, k=None):
    m, n, k = 32 if m is None else int(m), 8192 if n is None else int(n), 1024 if k is None else int(k)
    if (m, n, k) != (32, 8192, 1024) or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (n, k):
        raise ValueError('o_m032: the BF16 o matrix at m 32')
    packed = o_m032_pack(weight.contiguous())
    cw = from_dlpack(packed, assumed_align=16)
    op = o_m032_Resident(m, n, k)
    x0 = torch.zeros((m, k), dtype=torch.bfloat16, device=weight.device)
    y0 = torch.empty((m, n), dtype=torch.bfloat16, device=weight.device)
    fn = cute.compile(op, cw, from_dlpack(x0, assumed_align=16), from_dlpack(y0, assumed_align=16), gc_stream())

    def runner(x):
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        fn(cw, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), gc_stream())
        return y
    return runner


o_m032_U32, o_m032_I32, o_m032_F32, o_m032_I64 = cutlass.Uint32, cutlass.Int32, cutlass.Float32, cutlass.Int64
o_m032_CH, o_m032_CS = 4, 66


def o_m032_asm(res, asm, cons, *vals, loc=None, ip=None):
    ins = [v.ir_value(loc=loc, ip=ip) for v in vals]
    if len(res) == 1:
        return res[0](gc_llvm.inline_asm(res[0].mlir_type, ins, asm, cons, loc=loc, ip=ip))
    st = gc_ir.Type.parse('!llvm.struct<(' + ','.join(str(t.mlir_type) for t in res) + ')>')
    r = gc_llvm.inline_asm(st, ins, asm, cons, loc=loc, ip=ip)
    return tuple(t(gc_llvm.extractvalue(t.mlir_type, r, [i], loc=loc, ip=ip)) for i, t in enumerate(res))


@gc_op
def o_m032_ldg2(addr, *, loc=None, ip=None):
    return o_m032_asm((o_m032_U32,) * 2, 'ld.global.nc.v2.u32 {$0,$1}, [$2];', '=r,=r,l', o_m032_I64(addr), loc=loc, ip=ip)


@gc_op
def o_m032_popb(p, *, loc=None, ip=None):
    return gc_asm('{ .reg .pred q; .reg .b32 m; setp.ne.b32 q, $1, 0; vote.sync.ballot.b32 m, q, 0xffffffff; '
                  'popc.b32 $0, m; }', '=r,r', o_m032_I32(p), res=(o_m032_U32,), loc=loc, ip=ip)


@gc_op
def o_m032_prmt(a, b, sel, *, loc=None, ip=None):
    return o_m032_asm((o_m032_U32,), f'prmt.b32 $0, $1, $2, {sel};', '=r,r,r', a, b, loc=loc, ip=ip)


@gc_op
def o_m032_rotl4(v, *, loc=None, ip=None):
    return o_m032_asm((o_m032_U32,), 'shf.l.wrap.b32 $0, $1, $1, 4;', '=r,r', v, loc=loc, ip=ip)


def o_m032_decode(r, base4):
    d = []
    for lw0, lw1, nw in ((r[0], r[1], r[4]), (r[2], r[3], r[5])):
        ha, hb = (nw & 0x87878787) + base4, (o_m032_rotl4(nw) & 0x87878787) + base4
        d += [o_m032_prmt(lw0, ha, 0x5140), o_m032_prmt(lw0, ha, 0x7362), o_m032_prmt(lw1, hb, 0x5140),
              o_m032_prmt(lw1, hb, 0x7362)]
    return d


@gc_op
def o_m032_lds2(addr, *, loc=None, ip=None):
    return gc_asm('ld.shared.v2.u32 {$0,$1}, [$2];', '=r,=r,r', o_m032_U32(addr), res=(o_m032_U32,) * 2, loc=loc, ip=ip)


@gc_op
def o_m032_lds4(addr, *, loc=None, ip=None):
    return gc_asm('ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,r', o_m032_U32(addr), res=(o_m032_U32,) * 4,
                  loc=loc, ip=ip)


@gc_op
def o_m032_ldh(addr, *, loc=None, ip=None):
    return gc_asm('{ .reg .b16 h; ld.shared.b16 h, [$1]; cvt.f32.bf16 $0, h; }', '=f,r', o_m032_U32(addr),
                  res=(o_m032_F32,), loc=loc, ip=ip)


@gc_op
def o_m032_ldf2(addr, *, loc=None, ip=None):
    return gc_asm('ld.shared.v2.f32 {$0,$1}, [$2];', '=f,=f,r', o_m032_U32(addr), res=(o_m032_F32,) * 2, loc=loc, ip=ip)


@gc_op
def o_m032_stf2(addr, v0, v1, *, loc=None, ip=None):
    gc_asm('st.shared.v2.f32 [$0], {$1,$2};', 'r,f,f,~{memory}', o_m032_U32(addr), v0, v1, loc=loc, ip=ip)


@gc_op
def o_m032_st0(addr, *, loc=None, ip=None):
    gc_asm('st.shared.v4.u32 [$0], {0,0,0,0};', 'r,~{memory}', o_m032_U32(addr), loc=loc, ip=ip)


@gc_op
def o_m032_waitd(addr, *, loc=None, ip=None):
    gc_asm('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], 0; @!p bra W${:uid}; }',
           'r,~{memory}', o_m032_U32(addr), loc=loc, ip=ip)


@gc_op
def o_m032_wgmma_rs(a, db, acc, *, loc=None, ip=None):
    n = len(acc)
    d = '{' + ','.join('$' + str(i) for i in range(n)) + '}'
    asm = (f'wgmma.mma_async.sync.aligned.m64n{2 * n}k16.f32.bf16.bf16 {d}, {{${n},${n + 1},${n + 2},${n + 3}}}, '
           f'${n + 4}, 1, 1, 1, 0;')
    cons = ','.join(['=f'] * n + ['r'] * 4 + ['l'] + [str(i) for i in range(n)])
    return gc_asm(asm, cons, *a, cutlass.Uint64(db), *acc, res=(cutlass.Float32,) * n, loc=loc, ip=ip)


class o_m032_F12:
    def __init__(self, m, n, k):
        self.m, self.n, self.k = m, n, k
        self.S = k // 32
        self.NC = self.S // o_m032_CH
        self.cb = 4 * o_m032_CH * 768
        self.xb = m * 128
        self.xc = o_m032_CH // 2
        self.o_c = 1024
        self.o_x = self.o_c + -(-m * o_m032_CS * 8 // 1024) * 1024
        self.o_w = self.o_x + (k // 64) * self.xb
        self.smem = self.o_w + self.NC * self.cb
        self.rb = 256 + self.NC * self.cb
        assert m % 8 == 0 and m <= 32 and n % 64 == 0 and k % (32 * o_m032_CH) == 0 and self.NC <= 128

    @cute.jit
    def __call__(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, base4: cutlass.Uint32, stream: cuda.CUstream):
        sl = gc_sw128_layout(self.m)
        atom, tx = gc_cpasync.make_tiled_tma_atom(gc_cpasync.CopyBulkTensorTileG2SOp(), x, sl, (self.m, 64))
        self.kernel(wb, atom, tx, sl, y, base4).launch(grid=(self.n // 64, 1, 1), block=(160, 1, 1), smem=self.smem,
                                                       stream=stream)

    @cute.kernel
    def kernel(self, wb: cute.Tensor, atom: cute.CopyAtom, tx: cute.Tensor, sl: cute.ComposedLayout, y: cute.Tensor,
               base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        sb = gc_u32(sm)
        bar = cute.recast_ptr(sm, dtype=cutlass.Uint64)
        CH, NC, CS = o_m032_CH, self.NC, o_m032_CS
        if tid == 0:
            for i in cutlass.range_constexpr(NC):
                cute.arch.mbarrier_init(bar + i, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if tid == 0:
            desc = gc_tma_desc(atom, bar)
            for i in cutlass.range_constexpr(NC):
                cute.arch.mbarrier_arrive_and_expect_tx(bar + i, self.cb + self.xc * self.xb)
                for j in cutlass.range_constexpr(self.xc):
                    gc_tma2d(sm + self.o_x + (self.xc * i + j) * self.xb, desc, (self.xc * i + j) * 64, 0, bar + i)
                gc_bulk(sm + self.o_w + i * self.cb, wb.iterator + b * self.rb + 256 + i * self.cb, bar + i, self.cb)
        acc = cute.make_rmem_tensor(cute.make_layout(self.m // 2), o_m032_F32)
        acc.fill(0.0)
        if warp == 4:
            e0, e1 = o_m032_ldg2(wb.iterator.toint() + o_m032_I64(b * self.rb + lane * 8))
            for q in cutlass.range_constexpr(-(-self.m * CS // 64)):
                if q * 32 + lane < self.m * CS // 2:
                    o_m032_st0(sb + self.o_c + (q * 32 + lane) * 16)
            cnt = o_m032_I32(o_m032_popb(((e0 >> 31) != 0).to(o_m032_I32)))
            xr = sb + self.o_x + (lane // 8) * 1024 + (lane % 8) * 128
            for e in cutlass.range(0, cnt, unroll=1):
                p = o_m032_U32(cute.arch.shuffle_sync(e0, e))
                tv = o_m032_U32(cute.arch.shuffle_sync(e1, e))
                st, ln, iv = (p >> 16) & 31, (p >> 4) & 31, p & 15
                o_m032_waitd(sb + (st // CH) * 8)
                kk = st * 32 + ((iv >> 2) & 1) * 16 + ((iv >> 1) & 1) * 8 + (ln & 3) * 2 + (iv & 1)
                row = ((p >> 24) & 3) * 16 + (ln >> 2) + (iv >> 3) * 8
                wt = o_m032_asm((o_m032_F32,), 'mov.b32 $0, $1;', '=f,r', tv << 16)
                wd = o_m032_asm((o_m032_F32,), 'mov.b32 $0, $1;', '=f,r', tv & 0xFFFF0000)
                if lane < self.m:
                    xv = o_m032_ldh(xr + (kk >> 6) * self.xb + ((((kk >> 3) & 7) ^ (lane % 8)) << 4) + (kk & 7) * 2)
                    ca = sb + self.o_c + (lane * CS + row) * 8
                    ct, cd = o_m032_ldf2(ca)
                    o_m032_stf2(ca, ct + wt * xv, cd + wd * xv)
        else:
            sw = sb + self.o_w + warp * (CH * 768)
            cute.nvgpu.warpgroup.fence()
            for i in cutlass.range_constexpr(NC):
                gc_wait(bar + i, 0)
                dd = []
                for c in cutlass.range_constexpr(CH):
                    ub = sw + i * self.cb + c * 768
                    dd += o_m032_decode(o_m032_lds4(ub + lane * 16) + o_m032_lds2(ub + 512 + lane * 8), base4)
                cute.nvgpu.warpgroup.fence()
                for c in cutlass.range_constexpr(CH):
                    s = i * CH + c
                    d = dd[8 * c:8 * c + 8]
                    for h in cutlass.range_constexpr(2):
                        db = gc_desc(sm + self.o_x + (s // 2) * self.xb) + 2 * (2 * (s % 2) + h)
                        v = o_m032_wgmma_rs([d[2 * h], d[4 + 2 * h], d[2 * h + 1], d[5 + 2 * h]], db,
                                            tuple(acc[q] for q in range(self.m // 2)))
                        for q in cutlass.range_constexpr(self.m // 2):
                            acc[q] = v[q]
                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(1)
            cute.nvgpu.warpgroup.wait_group(0)
            gc_keep_all(acc, self.m // 2)
        cute.arch.sync_threads()
        ost = cute.make_tensor(cute.recast_ptr(sm + self.o_x, dtype=cutlass.BFloat16), cute.make_layout(self.m * 72))
        if warp < 4:
            cv = []
            for j in cutlass.range_constexpr(self.m // 8):
                for q in cutlass.range_constexpr(4):
                    tok = 8 * j + 2 * (lane % 4) + q % 2
                    cv.append(o_m032_ldf2(sb + self.o_c + (tok * CS + 16 * warp + lane // 4 + 8 * (q // 2)) * 8))
            for j in cutlass.range_constexpr(self.m // 8):
                for q in cutlass.range_constexpr(4):
                    tok = 8 * j + 2 * (lane % 4) + q % 2
                    ct, cd = cv[4 * j + q]
                    ost[tok * 72 + 16 * warp + lane // 4 + 8 * (q // 2)] = ((acc[4 * j + q] - cd) + ct).to(
                        cutlass.BFloat16)
        cute.arch.sync_threads()
        for z in range(tid, self.m * 8, 160):
            t = z // 8
            ch = z % 8
            gc_copy16(sm + self.o_x + t * 144 + ch * 16, y.iterator + t * self.n + b * 64 + ch * 8)


def o_m032_f12_pack(w):
    n, k = w.shape
    T, S = n // 16, k // 32
    NC = S // o_m032_CH
    lanes = w.view(T, 2, 8, S, 2, 2, 4, 2).permute(0, 3, 2, 6, 1, 4, 5, 7).reshape(T, S, 32, 16)
    bits = lanes.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    hist = torch.bincount(e71.flatten(), minlength=128)
    base = int(torch.stack([hist[i:i + 8].sum() for i in range(121)]).argmax())
    o = (e71 - base).clamp(0, 7)
    esc = (e71 < base) | (e71 > base + 7)
    codes = torch.cat([(o[..., G:G + 4] | (sign[..., G + 4:G + 8] << 3) | (o[..., [G + 5, G + 6, G + 7, G + 4]] << 4)
                        | (sign[..., G:G + 4] << 7)) for G in (0, 8)], dim=-1).to(torch.uint8)
    units = torch.cat([low.to(torch.uint8).reshape(T, S, 512), codes.reshape(T, S, 256)], dim=-1)
    ti, ji, li, ii = esc.nonzero(as_tuple=True)
    cta = ti // 4
    cnt = torch.bincount(cta, minlength=T // 4)
    if ti.numel() and int(cnt.max()) > 32:
        return None
    pos = (1 << 31) | ((ti % 4) << 24) | (ji << 16) | (li << 4) | ii
    dec16 = ((((sign << 7) | (base + o)) << 8) | low)[ti, ji, li, ii]
    val = bits[ti, ji, li, ii].to(torch.int64) | (dec16.to(torch.int64) << 16)
    order = torch.argsort(cta * 4096 + ji * 4 + ti % 4)
    cta, pos, val = cta[order], pos[order], val[order]
    slot = torch.arange(cta.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[cta]
    tab = torch.zeros(T // 4, 32, 2, dtype=torch.int64, device=w.device)
    tab[cta, slot, 0] = pos.to(torch.int64)
    tab[cta, slot, 1] = val
    tab = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32)
    body = units.view(T // 4, 4, NC, o_m032_CH, 768).permute(0, 2, 1, 3, 4).reshape(T // 4, NC * 4 * o_m032_CH * 768)
    out = torch.cat([tab.view(torch.uint8).view(T // 4, 256), body], dim=1)
    return out.contiguous().view(-1), base * 0x01010101


def o_m032_f12_args(m, n, k):
    return (gc_fake(cutlass.Uint8, (n * k * 3 // 2 + n // 64 * 256,)), gc_fake(cutlass.BFloat16, (m, k)),
            gc_fake(cutlass.BFloat16, (m, n)), cutlass.Uint32(0), cuda.CUstream(0))


def build_o_m032(weight, m=None, n=None, k=None):
    m, n, k = 32 if m is None else int(m), 8192 if n is None else int(n), 1024 if k is None else int(k)
    if (m, n, k) != (32, 8192, 1024) or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (n, k):
        raise ValueError('o_m032: the BF16 o matrix at m 32')
    p = o_m032_f12_pack(weight.contiguous())
    if p is None:
        return o_m032_build_bf16(weight, m, n, k)
    wb, base4 = p
    fn = cute.compile(o_m032_F12(m, n, k), *o_m032_f12_args(m, n, k))
    cwb, b4 = from_dlpack(wb, assumed_align=16), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        fn(cwb, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), b4, gc_stream())
        return y
    runner.keep = wb
    return runner




sk2_GRAPHS = {"o_m016": (8192, 1024, 2, 2, 1, 4, 2), "unpooler_m016": (8192, 4096, 2, 2, 2, 2, 1)}
sk2_CAP = 1024
sk2_I32, sk2_U32, sk2_F32 = cutlass.Int32, cutlass.Uint32, cutlass.Float32
sk2_INIT = 'mbarrier.init.shared.b64 [$0], $1;'
sk2_FENCE = 'fence.mbarrier_init.release.cluster;'
sk2_EXPECT = '{ .reg .b64 st; mbarrier.arrive.expect_tx.shared.b64 st, [$0], $1; }'
sk2_ARRIVE = '{ .reg .b64 st; mbarrier.arrive.shared.b64 st, [$0]; }'


def sk2_asm(asm, cons, *vals, res, loc=None, ip=None):
    ins = [v.ir_value(loc=loc, ip=ip) for v in vals]
    if len(res) == 1:
        return res[0](gc_llvm.inline_asm(res[0].mlir_type, ins, asm, cons, loc=loc, ip=ip))
    st = gc_ir.Type.parse('!llvm.struct<(' + ','.join(str(t.mlir_type) for t in res) + ')>')
    r = gc_llvm.inline_asm(st, ins, asm, cons, loc=loc, ip=ip)
    return tuple(t(gc_llvm.extractvalue(t.mlir_type, r, [i], loc=loc, ip=ip)) for i, t in enumerate(res))


@gc_op
def sk2_bar(asm, *v, loc=None, ip=None):
    gc_asm(asm, ','.join(['r'] * len(v) + ['~{memory}']), *[sk2_I32(a) for a in v], loc=loc, ip=ip)


@gc_op
def sk2_sleep(bar, par, *, loc=None, ip=None):
    gc_asm('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1, $2; @!p bra W${:uid}; }',
           'r,r,r,~{memory}', sk2_I32(bar), sk2_I32(par), sk2_I32(0x989680), loc=loc, ip=ip)


@gc_op
def sk2_wait(bar, par, *, loc=None, ip=None):
    gc_asm('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra W${:uid}; }',
           'r,r,~{memory}', sk2_I32(bar), sk2_I32(par), loc=loc, ip=ip)


@gc_op
def sk2_bulk(dst, src, nbytes, bar, *, loc=None, ip=None):
    gc_asm('cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];', 'r,l,r,r,~{memory}',
           sk2_I32(dst), cutlass.Int64(src), sk2_I32(nbytes), sk2_I32(bar), loc=loc, ip=ip)


@gc_op
def sk2_tma3(dst, desc, c2, bar, *, loc=None, ip=None):
    gc_asm('cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3, $4}], [$5];',
           'r,l,r,r,r,r,~{memory}', sk2_I32(dst), desc, sk2_I32(0), sk2_I32(0), sk2_I32(c2), sk2_I32(bar), loc=loc, ip=ip)


@gc_op
def sk2_lds(addr, n, t, w=32, *, loc=None, ip=None):
    regs = ','.join('$' + str(i) for i in range(n))
    asm = f'ld.shared{"" if n == 1 else ".v" + str(n)}.{"f" if t is sk2_F32 else "u"}{w} '
    asm += (regs if n == 1 else '{' + regs + '}') + f', [${n}];'
    return gc_asm(asm, ','.join(['=f' if t is sk2_F32 else '=r'] * n) + ',r', sk2_I32(addr), res=(t,) * n, loc=loc, ip=ip)


@gc_op
def sk2_sts(addr, *v, loc=None, ip=None):
    regs = ','.join('$' + str(i + 1) for i in range(len(v)))
    gc_asm(f'st.shared{"" if len(v) == 1 else ".v" + str(len(v))}.f32 [$0], ' + (regs if len(v) == 1 else '{' + regs + '}') + ';',
           'r,' + ','.join(['f'] * len(v)) + ',~{memory}', sk2_I32(addr), *v, loc=loc, ip=ip)


@gc_op
def sk2_ldsm(addr, *, loc=None, ip=None):
    return gc_asm('ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,r', sk2_I32(addr),
                  res=(sk2_U32,) * 4, loc=loc, ip=ip)


@gc_op
def sk2_mma(c, a, b0, b1, *, loc=None, ip=None):
    return sk2_asm('mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};',
                   '=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3', *a, b0, b1, *c, res=(sk2_F32,) * 4, loc=loc, ip=ip)


@gc_op
def sk2_prmt(a, b, sel, *, loc=None, ip=None):
    return sk2_asm(f'prmt.b32 $0, $1, $2, {sel};', '=r,r,r', a, b, res=(sk2_U32,), loc=loc, ip=ip)


@gc_op
def sk2_sel(a, b, c, *, loc=None, ip=None):
    return sk2_asm('lop3.b32 $0, $1, $2, $3, 0xD8;', '=r,r,r,r', a, b, sk2_U32(c), res=(sk2_U32,), loc=loc, ip=ip)


@gc_op
def sk2_f32(u, *, loc=None, ip=None):
    return sk2_asm('mov.b32 $0, $1;', '=f,r', sk2_U32(u), res=(sk2_F32,), loc=loc, ip=ip)


@gc_op
def sk2_fma(a, b, c, *, loc=None, ip=None):
    return sk2_asm('fma.rn.f32 $0, $1, $2, $3;', '=f,f,f,f', a, b, c, res=(sk2_F32,), loc=loc, ip=ip)


@gc_op
def sk2_stg_bf16x4(dst, v, *, loc=None, ip=None):
    gc_asm('{ .reg .b32 lo, hi; cvt.rn.bf16x2.f32 lo, $2, $1; cvt.rn.bf16x2.f32 hi, $4, $3; st.global.v2.b32 [$0], {lo, hi}; }',
           'l,f,f,f,f,~{memory}', cutlass.Int64(dst), *v, loc=loc, ip=ip)


def sk2_decode8(lw0, lw1, nw, base4):
    ha = sk2_sel(nw & 0x07070707, nw << 4, 0x80808080) + base4
    hb = sk2_sel((nw >> 4) & 0x07070707, nw, 0x80808080) + base4
    return [sk2_prmt(lw0, ha, 0x5140), sk2_prmt(lw0, ha, 0x7362), sk2_prmt(lw1, hb, 0x5140), sk2_prmt(lw1, hb, 0x7362)]


def sk2_delta(t, bq):
    hi = (t >> 8) & 0xFF
    dhi = (hi & 0x80) | sk2_U32(cutlass.select_((hi & 0x7F) < bq, bq, bq + 7))
    return sk2_f32(t << 16) - sk2_f32(((dhi << 8) | (t & 0xFF)) << 16)


class sk2_Kernel:
    def __init__(self, m, n, k, nt, nwr, wsk, upw, nacc, comp):
        self.m, self.n, self.k, self.nt, self.nwr, self.wsk, self.upw, self.nacc, self.comp = m, n, k, nt, nwr, wsk, upw, nacc, comp
        self.nw = nwr * wsk
        self.r = nwr * nt * 8
        self.ups = wsk * upw
        self.tu = 768 if comp else 1024
        self.wby = self.nw * upw * nt * self.tu
        self.xby = self.ups * 2048
        self.sst = (self.xby + self.wby + 1023) // 1024 * 1024
        self.nst = k // (self.ups * 64)
        self.nesc = 3 if comp else 0
        self.rp = self.r + (40 - self.r % 32) % 32
        self.cp = self.r + 1
        self.csz = (16 * self.cp + 3) // 4 * 4
        self.bars = 3 * self.sst
        self.corr = self.bars + 80
        self.tab = self.corr + self.nesc * self.csz * 4
        self.smem = self.tab + (8 * (sk2_CAP + 1) if comp else 0)

    @cute.jit
    def __call__(self, ws: cute.Tensor, x: cute.Tensor, y: cute.Tensor, tab: cute.Tensor, pmax: cutlass.Int32,
                 base4: cutlass.Uint32, stream: cuda.CUstream):
        x3 = cute.make_tensor(x.iterator, cute.make_layout((64, self.m, self.k // 64), stride=(1, self.k, 64)))
        sl = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
                                       cute.make_layout((64, 16, self.ups), stride=(1, 64, 1024)))
        atom, _ = gc_cpasync.make_tiled_tma_atom(gc_cpasync.CopyBulkTensorTileG2SOp(), x3, sl, (64, 16, self.ups))
        self.kernel(ws, atom, y, tab, pmax, base4).launch(grid=(self.n // self.r, 1, 1),
                                                          block=((self.nw + 1 + self.nesc) * 32, 1, 1),
                                                          smem=self.smem, stream=stream)

    @cute.kernel
    def kernel(self, ws: cute.Tensor, atom: cute.CopyAtom, y: cute.Tensor, tab: cute.Tensor, pmax: cutlass.Int32,
               base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        sb = sk2_I32(sm.toint())
        full0 = sb + self.bars
        empty0 = full0 + 24
        pbar = full0 + 48
        cbar = pbar + 8
        tabs = sb + self.tab
        wstride = self.n // self.r * self.wby
        if tid == 0:
            desc = gc_tma_desc(atom, cute.recast_ptr(sm + self.bars, dtype=cutlass.Uint64))
            wsrc = ws.iterator.toint() + cta * self.wby
            gc_asm('prefetch.tensormap [$0];', 'l,~{memory}', desc)
            sk2_bar(sk2_INIT, full0, 1)
            sk2_bar(sk2_FENCE)
            sk2_bar(sk2_EXPECT, full0, self.xby + self.wby)
            sk2_bulk(sb + self.xby, wsrc, self.wby, full0)
            sk2_tma3(sb, desc, 0, full0)
            if cutlass.const_expr(self.comp):
                sk2_bar(sk2_INIT, pbar, 1)
                sk2_bar(sk2_FENCE)
                sk2_bar(sk2_EXPECT, pbar, pmax * 8)
                sk2_bulk(tabs, tab.iterator.toint() + cta * pmax * 8, pmax * 8, pbar)
            sk2_bar(sk2_INIT, empty0, self.nw + self.nesc)
            for i in cutlass.range_constexpr(1, 3):
                sk2_bar(sk2_INIT, full0 + 8 * i, 1)
                sk2_bar(sk2_INIT, empty0 + 8 * i, self.nw + self.nesc)
            if cutlass.const_expr(self.comp):
                sk2_bar(sk2_INIT, cbar, 32 * self.nesc)
            sk2_bar(sk2_FENCE)
        cute.arch.sync_threads()
        if warp == self.nw:
            if lane == 0:
                desc = gc_tma_desc(atom, cute.recast_ptr(sm + self.bars, dtype=cutlass.Uint64))
                wsrc = ws.iterator.toint() + cta * self.wby
                for st in cutlass.range(1, self.nst, 1, unroll=1):
                    slot = st % 3
                    if st >= 3:
                        sk2_sleep(empty0 + 8 * slot, ((st // 3) - 1) & 1)
                    s0 = sb + slot * self.sst
                    sk2_bar(sk2_EXPECT, full0 + 8 * slot, self.xby + self.wby)
                    sk2_bulk(s0 + self.xby, wsrc + st * wstride, self.wby, full0 + 8 * slot)
                    sk2_tma3(s0, desc, st * self.ups, full0 + 8 * slot)
            cute.arch.sync_warp()
        elif warp > self.nw:
            if cutlass.const_expr(self.comp):
                self.escapes(warp - (self.nw + 1), lane, sb, full0, empty0, pbar, cbar, tabs, base4)
        else:
            self.consume(tid, warp, lane, cta, sb, full0, empty0, cbar, base4, y)

    @cute.jit
    def escapes(self, ew, lane, sb, full0, empty0, pbar, cbar, tabs, base4):
        cr = sb + self.corr + ew * (self.csz * 4)
        for i in range(lane, 16 * self.cp, 32):
            sk2_sts(cr + 4 * i, sk2_F32(0.0))
        sk2_sleep(pbar, 0)
        cnt = sk2_lds(tabs, 1, sk2_I32)
        bq = base4 & 0xFF
        pe = sk2_I32(1)
        for st in cutlass.range(self.nst, unroll=1):
            kbeg = st * (self.ups * 64)
            kend = kbeg + self.ups * 64
            slot = st % 3
            sk2_sleep(full0 + 8 * slot, (st // 3) & 1)
            if st % 3 != ew:
                while pe <= cnt and (sk2_lds(tabs + 8 * pe, 1, sk2_I32) & 0xFFFF) < kend:
                    pe = pe + 1
            else:
                xs = sb + slot * self.sst
                ex, ey = sk2_lds(tabs + 8 * pe, 2, sk2_I32)
                while pe <= cnt and (ex & 0xFFFF) < kend:
                    kk = ex & 0xFFFF
                    if lane < self.m and kk >= kbeg:
                        kl = kk - kbeg
                        kc = kl & 63
                        v = sk2_lds(xs + (kl >> 6) * 2048 + lane * 128 + (((kc >> 3) ^ (lane & 7)) << 4) + (kc & 7) * 2,
                                    1, sk2_U32, 16)
                        a = cr + 4 * (lane * self.cp + (ex >> 16))
                        sk2_sts(a, sk2_fma(sk2_delta(sk2_U32(ey), bq), sk2_f32(v << 16), sk2_lds(a, 1, sk2_F32)))
                    pe = pe + 1
                    ex, ey = sk2_lds(tabs + 8 * pe, 2, sk2_I32)
            cute.arch.sync_warp()
            if lane == 0:
                sk2_bar(sk2_ARRIVE, empty0 + 8 * slot)
        sk2_bar(sk2_ARRIVE, cbar)
        cute.arch.sync_warp()

    @cute.jit
    def consume(self, tid, warp, lane, cta, sb, full0, empty0, cbar, base4, y):
        nt, upw, tu = self.nt, self.upw, self.tu
        wk = warp % self.wsk if self.wsk > 1 else 0
        wr = warp // self.wsk if self.wsk > 1 else warp
        q = lane >> 3
        trow = (lane & 7) + 8 * (q & 1)
        xo = [trow * 128 + (((2 * j + (q >> 1)) ^ (lane & 7)) << 4) for j in range(4)]
        acc = cute.make_rmem_tensor(cute.make_layout(self.nacc * nt * 4), sk2_F32)
        acc.fill(0.0)
        for st in cutlass.range(self.nst, unroll=1):
            slot = st % 3
            sk2_wait(full0 + 8 * slot, (st // 3) & 1)
            s0 = sb + slot * self.sst
            for uu in cutlass.range_constexpr(upw):
                xt = s0 + (wk * upw + uu) * 2048
                wb = s0 + self.xby + (warp * upw + uu) * nt * tu
                if cutlass.const_expr(self.comp):
                    lw = [sk2_lds(wb + i * tu + lane * 16, 4, sk2_U32) for i in range(nt)]
                    cw = [sk2_lds(wb + i * tu + 512 + lane * 8, 2, sk2_U32) for i in range(nt)]
                else:
                    b = [sk2_lds(wb + i * tu + lane * 32, 4, sk2_U32) + sk2_lds(wb + i * tu + lane * 32 + 16, 4, sk2_U32)
                         for i in range(nt)]
                a = [sk2_ldsm(xt + xo[j]) for j in range(4)]
                if cutlass.const_expr(self.comp):
                    b = [sk2_decode8(lw[i][0], lw[i][1], cw[i][0], base4) + sk2_decode8(lw[i][2], lw[i][3], cw[i][1], base4)
                         for i in range(nt)]
                for j in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(nt):
                        c = ((uu * 4 + j) % self.nacc * nt + i) * 4
                        d = sk2_mma([acc[c + e] for e in range(4)], a[j], b[i][2 * j], b[i][2 * j + 1])
                        for e in cutlass.range_constexpr(4):
                            acc[c + e] = d[e]
            cute.arch.sync_warp()
            if lane == 0:
                sk2_bar(sk2_ARRIVE, empty0 + 8 * slot)
        if cutlass.const_expr(self.comp):
            sk2_wait(cbar, 0)
        cute.arch.barrier(barrier_id=1, number_of_threads=self.nw * 32)
        for i in cutlass.range_constexpr(nt):
            r0 = sb + 4 * ((wk * 16 + (lane >> 2)) * self.rp + (wr * nt + i) * 8 + 2 * (lane & 3))
            v = [acc[i * 4 + e] for e in range(4)]
            for c in cutlass.range_constexpr(1, self.nacc):
                v = [v[e] + acc[(c * nt + i) * 4 + e] for e in range(4)]
            sk2_sts(r0, v[0], v[1])
            sk2_sts(r0 + 32 * self.rp, v[2], v[3])
        cute.arch.barrier(barrier_id=1, number_of_threads=self.nw * 32)
        for idx in range(tid, self.r // 4 * self.m, self.nw * 32):
            tt = idx // (self.r // 4)
            row = idx % (self.r // 4) * 4
            v = [sk2_F32(0.0)] * 4
            for c in cutlass.range_constexpr(self.nesc):
                for e in cutlass.range_constexpr(4):
                    v[e] = v[e] + sk2_lds(sb + self.corr + 4 * (c * self.csz + tt * self.cp + row + e), 1, sk2_F32)
            for w in cutlass.range_constexpr(self.wsk):
                p = sk2_lds(sb + 4 * ((w * 16 + tt) * self.rp + row), 4, sk2_F32)
                v = [v[e] + p[e] for e in range(4)]
            sk2_stg_bf16x4(y.iterator.toint() + 2 * (tt * self.n + cta * self.r + row), v)


def sk2_tileunits(w):
    n, k = w.shape
    return w.view(n // 8, 8, k // 64, 4, 2, 4, 2).permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def sk2_compress(w):
    n, k = w.shape
    tu = sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    hist = torch.bincount(e71.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    o = (e71 - base).clamp(0, 7)
    esc = (e71 < base) | (e71 > base + 7)
    if int(esc.sum()) > n * k // 200:
        return None
    c8 = ((sign << 3) | o).to(torch.uint8)
    codes = torch.cat([c8[..., 0:4] | (c8[..., 4:8] << 4), c8[..., 8:12] | (c8[..., 12:16] << 4)], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(n // 8, k // 64, 512), codes.reshape(n // 8, k // 64, 256)], dim=-1)
    idx = esc.nonzero()
    wdec = ((((sign << 7) | (base + o)) << 8) | low)[esc].to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    if not bool(((wdec + (wtrue - wdec)) == wtrue).all()):
        return None
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    return packed.contiguous(), base * 0x01010101, rows, cols, bits[esc]


def sk2_table(rows, cols, wbits, n, r):
    ncta = n // r
    cta = rows // r
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, wbits = cta[order], rows[order], cols[order], wbits[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=rows.device)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=rows.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=rows.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % r) << 16) | cols).to(torch.int32)
    tab[cta, slot, 1] = wbits.to(torch.int32)
    return tab, pmax


def sk2_stream(tub, n, r, nt, nwr, wsk, upw):
    ar = lambda v: torch.arange(v, device=tub.device)
    ups = wsk * upw
    s, c = ar(tub.shape[1] // ups).view(-1, 1, 1, 1, 1), ar(n // r).view(1, -1, 1, 1, 1)
    w, uu, t = ar(nwr * wsk).view(1, 1, -1, 1, 1), ar(upw).view(1, 1, 1, -1, 1), ar(nt).view(1, 1, 1, 1, -1)
    return tub[c * (r // 8) + (w // wsk) * nt + t, s * ups + (w % wsk) * upw + uu].contiguous().view(-1)


def sk2_build(graph, weight, m, n, k):
    n0, k0, nt, nwr, wsk, upw, nacc = sk2_GRAPHS[graph]
    m, n, k = 16 if m is None else int(m), n0 if n is None else int(n), k0 if k is None else int(k)
    if (m, n, k) != (16, n0, k0) or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (n, k):
        raise ValueError(f'{graph}: the BF16 matrix at m 16')
    w = weight.contiguous()
    r = nwr * nt * 8
    comp = sk2_compress(w)
    tab = torch.zeros(n // r * sk2_CAP * 2, dtype=torch.int32, device=w.device)
    pmax, base4 = 0, 0
    if comp is not None:
        t, pmax = sk2_table(*comp[2:], n, r)
        if pmax > sk2_CAP:
            comp, pmax = None, 0
        else:
            tab[:t.numel()] = t.view(-1)
            base4 = comp[1]
    units = comp[0] if comp is not None else sk2_tileunits(w).contiguous().view(torch.uint8).view(n // 8, k // 64, 1024)
    ws = sk2_stream(units, n, r, nt, nwr, wsk, upw)
    op = sk2_Kernel(m, n, k, nt, nwr, wsk, upw, nacc, comp is not None)
    cws, ctab = from_dlpack(ws, assumed_align=16), from_dlpack(tab, assumed_align=16)
    x0 = torch.zeros((m, k), dtype=torch.bfloat16, device=w.device)
    y0 = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
    fn = cute.compile(op, cws, from_dlpack(x0, assumed_align=16), from_dlpack(y0, assumed_align=16), ctab,
                      cutlass.Int32(0), cutlass.Uint32(0), gc_stream())
    pm, b4 = cutlass.Int32(pmax), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        fn(cws, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), ctab, pm, b4, gc_stream())
        return y
    return runner


def build_o_m016(weight, m=None, n=None, k=None):
    return sk2_build("o_m016", weight, m, n, k)


def build_unpooler_m016(weight, m=None, n=None, k=None):
    return sk2_build("unpooler_m016", weight, m, n, k)




import cutlass.experimental.cuda as qkv_gate_m256_tm


class qkv_gate_m256_Qsk:
    ST = 26624
    SMEM = 8 * 26624 + 16 * 8

    @cute.jit
    def __call__(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor, ws: cute.Tensor, cnt: cute.Tensor,
                 stream: cuda.CUstream):
        tm = qkv_gate_m256_tm
        tx = tm.create_tensor_map_tiled_from_view(x, (64, 64), swizzle=tm.TensorMapSwizzle.s128b,
                                                  l2_promotion=tm.TensorMapL2Promotion.l2_256b)
        self.kernel(tx, w, y, ws, cnt).launch(grid=(128, 1, 1), block=(288, 1, 1), smem=self.SMEM, stream=stream)

    @cute.kernel
    def kernel(self, tx: cutlass.GridConstant[qkv_gate_m256_tm.TensorMap], w: cute.Tensor, y: cute.Tensor,
               ws: cute.Tensor, cnt: cute.Tensor):
        ST = self.ST
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        full = cute.recast_ptr(sm + 8 * ST, dtype=cutlass.Uint64)
        empty = full + 8
        r = b // 64
        tile = b % 64
        nt = tile // 4
        mt = tile % 4
        g = t // 128
        tid = t % 128
        if t == 0:
            for s in cutlass.range_constexpr(8):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if g == 2:
            if tid == 0:
                desc = tx.get_ptr().toint()
                wb = w.iterator + (nt * 128 + r * 64) * 18432
                for s in cutlass.range(64, unroll=1):
                    slot = s % 8
                    if s >= 8:
                        gc_wait(empty + slot, (s // 8 + 1) % 2)
                    cute.arch.mbarrier_arrive_and_expect_tx(full + slot, ST)
                    gc_tma2d(sm + slot * ST, desc, (r * 64 + s) * 64, mt * 64, full + slot)
                    gc_bulk(sm + slot * ST + 8192, wb + s * 18432, full + slot, 18432)
        else:
            cw = g
            acc = cute.make_rmem_tensor(cute.make_layout(72), cutlass.Float32)
            acc.fill(0.0)
            d0 = gc_desc(sm + cw * ST)
            for j in cutlass.range(8, unroll=1):
                for u in cutlass.range_constexpr(4):
                    gc_wait(full + cw + 2 * u, j % 2)
                    da = d0 + u * 2 * ST // 16
                    cute.nvgpu.warpgroup.fence()
                    for q in cutlass.range_constexpr(4):
                        v = gc_wgmma_ss(da + 2 * q, da + 512 + 2 * q, tuple(acc[i] for i in range(72)))
                        for i in cutlass.range_constexpr(72):
                            acc[i] = v[i]
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(0)
                    gc_keep_all(acc, 72)
                    if tid == 0:
                        cute.arch.mbarrier_arrive(empty + cw + 2 * u)
            warp = tid // 32
            lane = tid % 32
            t64 = tid % 64
            kp = (warp // 2) ^ r
            if cw != kp:
                for q in cutlass.range_constexpr(18):
                    qkv_gate_m256_sts4(gc_u32(sm + cw * ST + q * 1024 + t64 * 16), *(acc[4 * q + e] for e in range(4)))
            cute.arch.barrier(barrier_id=1, number_of_threads=256)
            if cw == kp:
                for q in cutlass.range_constexpr(18):
                    v = qkv_gate_m256_lds4(gc_u32(sm + (1 - cw) * ST + q * 1024 + t64 * 16))
                    for e in cutlass.range_constexpr(4):
                        acc[4 * q + e] = cute.math.add(acc[4 * q + e], v[e], ftz=True)
                wsa = ws.iterator.toint() + ((tile * 2 + (r ^ cw)) * 1152 + t64) * 16
                ctr = cnt.iterator.toint() + tile * 4
                if cw == 1:
                    for q in cutlass.range_constexpr(18):
                        qkv_gate_m256_stcg4(wsa + q * 1024, *(acc[4 * q + e] for e in range(4)))
                    cute.arch.barrier(barrier_id=2, number_of_threads=64)
                    if t64 == 0:
                        qkv_gate_m256_signal(ctr)
                else:
                    if t64 == 0:
                        qkv_gate_m256_await(ctr)
                    cute.arch.barrier(barrier_id=3, number_of_threads=64)
                    for q in cutlass.range_constexpr(18):
                        v = qkv_gate_m256_ldcg4(wsa + q * 1024)
                        for e in cutlass.range_constexpr(4):
                            acc[4 * q + e] = cute.math.add(acc[4 * q + e], v[e], ftz=True)
                    stg = sm + 2 * ST
                    a = gc_u32(stg) + ((warp % 2) * 16 + lane // 4) * 304 + (lane % 4) * 4
                    for q in cutlass.range_constexpr(18):
                        qkv_gate_m256_stbf2(a + q * 16, acc[4 * q], acc[4 * q + 1])
                        qkv_gate_m256_stbf2(a + 8 * 304 + q * 16, acc[4 * q + 2], acc[4 * q + 3])
                    cute.arch.barrier(barrier_id=3, number_of_threads=64)
                    for i in cutlass.range_constexpr(9):
                        rr = (t64 + 64 * i) // 18
                        ch = (t64 + 64 * i) % 18
                        gc_copy16(stg + rr * 304 + ch * 16, y.iterator + (mt * 64 + 32 * r + rr) * 2304 + nt * 144 + ch * 8)


@gc_op
def qkv_gate_m256_sts4(a, v0, v1, v2, v3, *, loc=None, ip=None):
    gc_asm('st.shared.v4.f32 [$0], {$1, $2, $3, $4};', 'r,f,f,f,f,~{memory}', a, v0, v1, v2, v3, loc=loc, ip=ip)


@gc_op
def qkv_gate_m256_lds4(a, *, loc=None, ip=None):
    return gc_asm('ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];', '=f,=f,=f,=f,r,~{memory}', a,
                  res=(cutlass.Float32,) * 4, loc=loc, ip=ip)


@gc_op
def qkv_gate_m256_stcg4(a, v0, v1, v2, v3, *, loc=None, ip=None):
    gc_asm('st.global.cg.v4.f32 [$0], {$1, $2, $3, $4};', 'l,f,f,f,f,~{memory}', a, v0, v1, v2, v3, loc=loc, ip=ip)


@gc_op
def qkv_gate_m256_ldcg4(a, *, loc=None, ip=None):
    return gc_asm('ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];', '=f,=f,=f,=f,l,~{memory}', a,
                  res=(cutlass.Float32,) * 4, loc=loc, ip=ip)


@gc_op
def qkv_gate_m256_signal(c, *, loc=None, ip=None):
    gc_asm('fence.acq_rel.gpu; red.relaxed.gpu.global.add.s32 [$0], 1;', 'l,~{memory}', c, loc=loc, ip=ip)


@gc_op
def qkv_gate_m256_await(c, *, loc=None, ip=None):
    gc_asm('{ .reg .b32 t, v; .reg .pred p; atom.global.add.s32 t, [$0+2048], 1; shr.s32 t, t, 1; add.s32 t, t, 1; '
           'shl.b32 t, t, 1; W${:uid}: ld.acquire.gpu.global.b32 v, [$0]; setp.lt.s32 p, v, t; @p bra W${:uid}; }',
           'l,~{memory}', c, loc=loc, ip=ip)


@gc_op
def qkv_gate_m256_stbf2(a, lo, hi, *, loc=None, ip=None):
    gc_asm('{ .reg .b32 h; cvt.rn.bf16x2.f32 h, $2, $1; st.shared.b32 [$0], h; }', 'r,f,f,~{memory}', a, lo, hi,
           loc=loc, ip=ip)


def qkv_gate_m256_pack(w):
    t = w.view(16, 144, 128, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(144, device=w.device)[:, None]
    return t[:, :, r, torch.arange(8, device=w.device) ^ (r & 7)].contiguous().view(-1).view(torch.uint8)


def build_qkv_gate_m256(weight, m=None, n=None, k=None):
    m, n, k = 256 if m is None else int(m), 2304 if n is None else int(n), 8192 if k is None else int(k)
    if (m, n, k) != (256, 2304, 8192) or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (n, k):
        raise ValueError('qkv_gate_m256: the BF16 qkv_gate matrix at m 256')
    dev = weight.device
    held = (qkv_gate_m256_pack(weight.contiguous()), torch.zeros(128 * 4608, dtype=torch.float32, device=dev),
            torch.zeros(1024, dtype=torch.int32, device=dev))
    cw, cws, ccnt = (from_dlpack(t, assumed_align=16) for t in held)
    x0 = torch.zeros((m, k), dtype=torch.bfloat16, device=dev)
    y0 = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    fn = cute.compile(qkv_gate_m256_Qsk(), cw, from_dlpack(x0, assumed_align=16), from_dlpack(y0, assumed_align=16),
                      cws, ccnt, gc_stream())

    def runner(x):
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        fn(cw, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), cws, ccnt, gc_stream())
        return y
    runner.held = held
    return runner




# ===== BEGIN D_cgemv =====
# ----- qkv_gate / o / pooler / unpooler at m 1: a CuTe DSL port of vjeux's cgemv_kernel<ROWS, NTH, K> (okc-2026,
# commit f35a41e, Apache License 2.0, Copyright the original author).
cgemv_m001_CAP = 1024
cgemv_m001_U32, cgemv_m001_F32 = cutlass.Uint32, cutlass.Float32
cgemv_m001_CONFIG = {"qkv_gate": (2304, 8192, 2, 256, 1), "o": (8192, 1024, 2, 64, 0), "pooler": (4096, 8192, 2, 512, 0),
                     "unpooler": (1024, 4096, 2, 128, 9)}


def cgemv_m001_asm(ret, code, cons, *vals, loc=None, ip=None):
    return gc_llvm.inline_asm(ret, [v.ir_value(loc=loc, ip=ip) for v in vals], code, cons, loc=loc, ip=ip)


@gc_op
def cgemv_m001_ld(ptr, n, *, loc=None, ip=None):
    regs = ','.join('$' + str(i) for i in range(n))
    st = cgemv_m001_asm(gc_ir.Type.parse('!llvm.struct<(' + ','.join(['i32'] * n) + ')>'),
                        f'ld.global.nc.v{n}.u32 {{{regs}}}, [${n}];', '=r,' * n + 'l', ptr.toint(loc=loc, ip=ip),
                        loc=loc, ip=ip)
    return tuple(cgemv_m001_U32(gc_llvm.extractvalue(cgemv_m001_U32.mlir_type, st, [i], loc=loc, ip=ip)) for i in range(n))


@gc_op
def cgemv_m001_f32(u, *, loc=None, ip=None):
    return cgemv_m001_F32(gc_llvm.bitcast(cgemv_m001_F32.mlir_type, u.ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@gc_op
def cgemv_m001_prmt(a, b, sel, *, loc=None, ip=None):
    return cgemv_m001_U32(cgemv_m001_asm(cgemv_m001_U32.mlir_type, f'prmt.b32 $0, $1, $2, {sel};', '=r,r,r', a, b,
                                         loc=loc, ip=ip))


@gc_op
def cgemv_m001_fop(op, *v, loc=None, ip=None):
    return cgemv_m001_F32(cgemv_m001_asm(cgemv_m001_F32.mlir_type,
                                         f'{op}.rn.f32 $0, ' + ', '.join('$' + str(i + 1) for i in range(len(v))) + ';',
                                         ','.join(['=f'] + ['f'] * len(v)), *v, loc=loc, ip=ip))


class cgemv_m001_Gemv:
    def __init__(self, n, k, rows, nth, minb, comp):
        self.n, self.k, self.rows, self.nth, self.minb, self.comp = n, k, rows, nth, minb, comp
        self.bounds = {'min_blocks_per_mp': minb} if minb else {}
        self.per, self.nwarp = k // (16 * nth), nth // 32

    @cute.jit
    def __call__(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, tab: cute.Tensor, pmax: cutlass.Int32,
                 base4: cutlass.Uint32, stream: cuda.CUstream):
        nt = self.nth + (32 if self.comp else 0)
        self.kernel(wb, x, y, tab, pmax, base4).launch(grid=(self.n // self.rows, 1, 1), block=(nt, 1, 1),
                                                       max_number_threads=(nt, 1, 1), stream=stream, **self.bounds)

    @cute.kernel
    def kernel(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, tab: cute.Tensor, pmax: cutlass.Int32,
               base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        nq = self.nwarp + (1 if self.comp else 0)
        red = utils.SmemAllocator().allocate_tensor(cgemv_m001_F32, cute.make_layout((self.rows, nq), stride=(nq, 1)))
        if tid // 32 == self.nwarp:
            if cutlass.const_expr(self.comp):
                self.escapes(tid % 32, cta, x, tab, pmax, base4, red)
        else:
            self.rows_dot(tid, cta, wb, x, base4, red)
        cute.arch.sync_threads()
        if tid < self.rows:
            v = cgemv_m001_F32(0.0)
            for q in cutlass.range_constexpr(nq):
                v = cgemv_m001_fop('add', v, red[tid, q])
            y[0, cta * self.rows + tid] = v.to(cutlass.BFloat16)

    @cute.jit
    def escapes(self, lane, cta, x, tab, pmax, base4, red):
        tb = tab.iterator + cta * (pmax * 2)
        e0, e1 = cgemv_m001_U32(0), cgemv_m001_U32(0)
        if lane < pmax:
            e0, e1 = cgemv_m001_ld(tb + lane * 2, 2)
        cnt = cutlass.Int32(cute.arch.shuffle_sync(e0, 0))
        bq = base4 & 0xFF
        ec = cute.make_rmem_tensor(cute.make_layout(self.rows), cgemv_m001_F32)
        ec.fill(0.0)
        for i0 in range(0, cnt + 1, 32):
            i = i0 + lane
            en0, en1 = e0, e1
            if i0 > 0:
                en0, en1 = cgemv_m001_U32(0), cgemv_m001_U32(0)
                if i <= cnt:
                    en0, en1 = cgemv_m001_ld(tb + i * 2, 2)
            if (i >= 1) & (i <= cnt):
                hi = (en1 >> 8) & 0xFF
                dhi = (hi & 0x80) | (bq + 7)
                if (hi & 0x7F) < bq:
                    dhi = (hi & 0x80) | bq
                delta = cgemv_m001_fop('sub', cgemv_m001_f32(en1 << 16), cgemv_m001_f32(((dhi << 8) | (en1 & 0xFF)) << 16))
                c = cgemv_m001_fop('mul', x[0, cutlass.Int32(en0 & 0xFFFF)].to(cgemv_m001_F32), delta)
                rl = cutlass.Int32(en0 >> 16)
                for r in cutlass.range_constexpr(self.rows):
                    a = cgemv_m001_F32(0.0)
                    if rl == r:
                        a = c
                    ec[r] = cgemv_m001_fop('add', ec[r], a)
        for r in cutlass.range_constexpr(self.rows):
            v = ec[r]
            for o in cutlass.range_constexpr(5):
                v = cgemv_m001_fop('add', v, cute.arch.shuffle_sync_bfly(v, 16 >> o))
            if lane == 0:
                red[r, self.nwarp] = v

    @cute.jit
    def rows_dot(self, tid, cta, wb, x, base4, red):
        rows, nth, per, k = self.rows, self.nth, self.per, self.k
        lw, cw = [], []
        for r in cutlass.range_constexpr(rows):
            for j in cutlass.range_constexpr(per):
                e = (cta * rows + r) * (k // 2) + j * 8 * nth + 8 * tid
                if cutlass.const_expr(self.comp):
                    lw.append(cgemv_m001_ld(wb.iterator + 2 * e, 4))
                    cw.append(cgemv_m001_ld(wb.iterator + (self.n * k + e), 2))
                else:
                    lw.append(cgemv_m001_ld(wb.iterator + 4 * e, 4) + cgemv_m001_ld(wb.iterator + (4 * e + 16), 4))
        xv = []
        for j in cutlass.range_constexpr(per):
            xp = x.iterator + (j * 16 * nth + 16 * tid)
            xv.append(cgemv_m001_ld(xp, 4) + cgemv_m001_ld(xp + 8, 4))
        hmask = cgemv_m001_U32(0xFFFF0000)
        acc = [cgemv_m001_F32(0.0)] * rows
        for j in cutlass.range_constexpr(per):
            xf = []
            for e in cutlass.range_constexpr(8):
                xf += [cgemv_m001_f32(xv[j][e] << 16), cgemv_m001_f32(xv[j][e] & hmask)]
            for r in cutlass.range_constexpr(rows):
                if cutlass.const_expr(self.comp):
                    lws, c = lw[r * per + j], cw[r * per + j]
                    p = []
                    for g in cutlass.range_constexpr(2):
                        ha = ((c[g] & 0x07070707) + base4) | ((c[g] << 4) & cgemv_m001_U32(0x80808080))
                        hb = (((c[g] >> 4) & 0x07070707) + base4) | (c[g] & cgemv_m001_U32(0x80808080))
                        p += [cgemv_m001_prmt(lws[2 * g], ha, 0x5140), cgemv_m001_prmt(lws[2 * g], ha, 0x7362),
                              cgemv_m001_prmt(lws[2 * g + 1], hb, 0x5140), cgemv_m001_prmt(lws[2 * g + 1], hb, 0x7362)]
                else:
                    p = lw[r * per + j]
                v = acc[r]
                for e in cutlass.range_constexpr(8):
                    v = cgemv_m001_fop('fma', cgemv_m001_f32(p[e] << 16), xf[2 * e], v)
                    v = cgemv_m001_fop('fma', cgemv_m001_f32(p[e] & hmask), xf[2 * e + 1], v)
                acc[r] = v
        lane, warp = tid % 32, tid // 32
        for r in cutlass.range_constexpr(rows):
            v = acc[r]
            for o in cutlass.range_constexpr(5):
                v = cgemv_m001_fop('add', v, cute.arch.shuffle_sync_bfly(v, 16 >> o))
            if lane == 0:
                red[r, warp] = v


def cgemv_m001_compress(w, rows):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    e71 = hi & 0x7F
    hist = torch.bincount(e71.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    o = (e71 - base).clamp(0, 7)
    esc = (e71 < base) | (e71 > base + 7)
    if int(esc.sum()) > n * k // 200:
        return None
    rr, cc = esc.nonzero(as_tuple=True)
    dec = ((((hi[rr, cc] >> 7) << 7 | (base + o[rr, cc])) << 8) | (bits[rr, cc] & 0xFF)).to(torch.int16).view(torch.bfloat16)
    wtrue = w[rr, cc].float()
    if not bool(((dec.float() + (wtrue - dec.float())) == wtrue).all()):
        return None
    cta = rr // rows
    counts = torch.bincount(cta, minlength=n // rows)
    pmax = int(counts.max()) + 1
    if pmax > cgemv_m001_CAP:
        return None
    slot = torch.arange(rr.numel(), device=w.device) - (torch.cumsum(counts, 0) - counts)[cta] + 1
    flat = torch.zeros(n // rows * cgemv_m001_CAP * 2, dtype=torch.int32, device=w.device)
    tab = flat[:n // rows * pmax * 2].view(n // rows, pmax, 2)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rr % rows) << 16) | cc).to(torch.int32)
    tab[cta, slot, 1] = bits[rr, cc]
    g = (((hi >> 7) << 3) | o).to(torch.uint8).view(n, k // 8, 8)
    planes = torch.cat([(bits & 0xFF).to(torch.uint8).view(-1), (g[:, :, :4] | (g[:, :, 4:] << 4)).view(-1)])
    return planes, flat, pmax, base * 0x01010101


def cgemv_m001_build(layer, weight, m, n, k, minb=None):
    n0, k0, rows, nth, minb0 = cgemv_m001_CONFIG[layer]
    minb = minb0 if minb is None else minb
    if (1 if m is None else m, n or n0, k or k0) != (1, n0, k0) or weight.dtype != torch.bfloat16:
        raise ValueError(f'{layer}: the BF16 matrix at m 1')
    w = weight[:n0, :k0].contiguous()
    comp = cgemv_m001_compress(w, rows)
    if comp is None:
        comp = (w.view(-1).view(torch.uint8), torch.zeros(n0 // rows * cgemv_m001_CAP * 2, dtype=torch.int32,
                                                          device=w.device), 0, 0)
    wb, tab, pmax, base4 = comp
    op = cgemv_m001_Gemv(n0, k0, rows, nth, minb, pmax > 0)
    cwb, ctab = from_dlpack(wb, assumed_align=16), from_dlpack(tab, assumed_align=16)
    x0, y0 = (torch.empty((1, d), dtype=torch.bfloat16, device=w.device) for d in (k0, n0))
    fn = cgemv_m001_compile(op, cwb, from_dlpack(x0, assumed_align=16), from_dlpack(y0, assumed_align=16), ctab,
                            gc_stream())
    pm, b4 = cutlass.Int32(pmax), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((1, n0), dtype=torch.bfloat16, device=x.device)
        fn(cwb, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), ctab, pm, b4, gc_stream())
        return y
    return runner


def build_qkv_gate_m001(weight, m=None, n=None, k=None):
    return cgemv_m001_build('qkv_gate', weight, m, n, k)


def build_o_m001(weight, m=None, n=None, k=None):
    return cgemv_m001_build('o', weight, m, n, k)


def build_pooler_m001(weight, m=None, n=None, k=None):
    return cgemv_m001_build('pooler', weight, m, n, k)


def build_unpooler_m001(weight, m=None, n=None, k=None):
    return cgemv_m001_build('unpooler', weight, m, n, k)


def cgemv_m001_compile(op, wb, x, y, tab, stream):
    return cute.compile(op, wb, x, y, tab, cutlass.Int32(0), cutlass.Uint32(0), stream)





router_m032_CFG = (16, 6, 2, 16, 0, True)


def router_m032_build(weight, m=None, n=None, k=None):
    m, n, k = 32 if m is None else int(m), 256 if n is None else int(n), 8192 if k is None else int(k)
    if (m, n, k) != (32, 256, 8192) or weight.dtype != torch.float32 or not weight.is_cuda or tuple(weight.shape) != (n, k):
        raise ValueError('router m32: the CUDA FP32 [256, 8192] router weight at m 32')
    op = router_rz_Gemm(m, router_m032_CFG)
    if op.tiles * 4 * op.split > torch.cuda.get_device_properties(weight.device).multi_processor_count:
        raise ValueError('router m32: the split-K grid must be co-resident')
    wp = router_rz_pack(weight.contiguous()).view(-1).view(torch.uint8)
    tc = torch.zeros(2 * op.tiles * 4, dtype=torch.int32, device=weight.device)
    cw, ct = from_dlpack(wp, assumed_align=16), from_dlpack(tc, assumed_align=16)
    x0 = torch.empty((m, k), dtype=torch.bfloat16, device=weight.device)
    y0 = torch.empty((m, n), dtype=torch.float32, device=weight.device)
    fn = cute.compile(op, cw, from_dlpack(x0, assumed_align=16), from_dlpack(y0, assumed_align=16), ct, make_fake_stream())

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != wp.device:
            raise ValueError('router m32: activation shape/dtype/device mismatch')
        y = torch.empty((m, n), dtype=torch.float32, device=x.device)
        fn(cw, from_dlpack(x.contiguous(), assumed_align=16), from_dlpack(y, assumed_align=16), ct, cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner.state = (wp, tc)
    return runner




class o32y_F12:
    def __init__(self, m, n, k, ds=0, ncw=1):
        self.m, self.n, self.k, self.ds, self.ncw = m, n, k, ds, ncw
        self.S = k // 32
        self.NC = self.S // o_m032_CH
        self.cb = 4 * o_m032_CH * 768
        self.xb = m * 128
        self.xc = o_m032_CH // 2
        self.o_c = 1024
        self.o_x = self.o_c + -(-m * o_m032_CS * 8 // 1024) * 1024
        self.o_w = self.o_x + (k // 64) * self.xb
        self.smem = self.o_w + self.NC * self.cb
        self.rb = 256 + self.NC * self.cb
        assert m % 8 == 0 and m <= 32 and n % 64 == 0 and k % (32 * o_m032_CH) == 0 and self.NC <= 128

    @cute.jit
    def __call__(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, base4: cutlass.Uint32, stream: cuda.CUstream):
        sl = gc_sw128_layout(self.m)
        atom, tx = gc_cpasync.make_tiled_tma_atom(gc_cpasync.CopyBulkTensorTileG2SOp(), x, sl, (self.m, 64))
        self.kernel(wb, atom, tx, sl, y, base4).launch(grid=(self.n // 64, 1, 1), block=(32 * (4 + self.ncw), 1, 1), smem=self.smem,
                                                       stream=stream)

    @cute.kernel
    def kernel(self, wb: cute.Tensor, atom: cute.CopyAtom, tx: cute.Tensor, sl: cute.ComposedLayout, y: cute.Tensor,
               base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        sb = gc_u32(sm)
        bar = cute.recast_ptr(sm, dtype=cutlass.Uint64)
        CH, NC, CS = o_m032_CH, self.NC, o_m032_CS
        if tid == 0:
            for i in cutlass.range_constexpr(NC):
                cute.arch.mbarrier_init(bar + i, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if tid == 0:
            desc = gc_tma_desc(atom, bar)
            for i in cutlass.range_constexpr(NC):
                cute.arch.mbarrier_arrive_and_expect_tx(bar + i, self.cb + self.xc * self.xb)
                for j in cutlass.range_constexpr(self.xc):
                    gc_tma2d(sm + self.o_x + (self.xc * i + j) * self.xb, desc, (self.xc * i + j) * 64, 0, bar + i)
                gc_bulk(sm + self.o_w + i * self.cb, wb.iterator + b * self.rb + 256 + i * self.cb, bar + i, self.cb)
        acc = cute.make_rmem_tensor(cute.make_layout(self.m // 2), o_m032_F32)
        acc.fill(0.0)
        if warp >= 4:
            if cutlass.const_expr(self.ncw == 1):
                    e0, e1 = o_m032_ldg2(wb.iterator.toint() + o_m032_I64(b * self.rb + lane * 8))
                    for q in cutlass.range_constexpr(-(-self.m * CS // 64)):
                        if q * 32 + lane < self.m * CS // 2:
                            o_m032_st0(sb + self.o_c + (q * 32 + lane) * 16)
                    cnt = o_m032_I32(o_m032_popb(((e0 >> 31) != 0).to(o_m032_I32)))
                    xr = sb + self.o_x + (lane // 8) * 1024 + (lane % 8) * 128
                    for e in cutlass.range(0, cnt, unroll=1):
                        p = o_m032_U32(cute.arch.shuffle_sync(e0, e))
                        tv = o_m032_U32(cute.arch.shuffle_sync(e1, e))
                        st, ln, iv = (p >> 16) & 31, (p >> 4) & 31, p & 15
                        o_m032_waitd(sb + (st // CH) * 8)
                        kk = st * 32 + ((iv >> 2) & 1) * 16 + ((iv >> 1) & 1) * 8 + (ln & 3) * 2 + (iv & 1)
                        row = ((p >> 24) & 3) * 16 + (ln >> 2) + (iv >> 3) * 8
                        wt = o_m032_asm((o_m032_F32,), 'mov.b32 $0, $1;', '=f,r', tv << 16)
                        wd = o_m032_asm((o_m032_F32,), 'mov.b32 $0, $1;', '=f,r', tv & 0xFFFF0000)
                        if lane < self.m:
                            xv = o_m032_ldh(xr + (kk >> 6) * self.xb + ((((kk >> 3) & 7) ^ (lane % 8)) << 4) + (kk & 7) * 2)
                            ca = sb + self.o_c + (lane * CS + row) * 8
                            ct, cd = o_m032_ldf2(ca)
                            o_m032_stf2(ca, ct + wt * xv, cd + wd * xv)
            else:
                cw = warp - 4
                e0, e1 = o_m032_ldg2(wb.iterator.toint() + o_m032_I64(b * self.rb + lane * 8))
                for q in cutlass.range_constexpr(-(-self.m * CS // 64)):
                    z = q * 32 + lane
                    if (z < self.m * CS // 2) & (((z % (CS // 2)) % self.ncw) == cw):
                        o_m032_st0(sb + self.o_c + z * 16)
                cnt = o_m032_I32(o_m032_popb(((e0 >> 31) != 0).to(o_m032_I32)))
                rl = ((e0 >> 24) & 3) * 16 + (((e0 >> 4) & 31) >> 2) + ((e0 & 15) >> 3) * 8
                mine = (lane < cnt) & ((((rl >> 1) % self.ncw)) == cw)
                mask = o32y_ballot(mine.to(o_m032_I32))
                xr = sb + self.o_x + (lane // 8) * 1024 + (lane % 8) * 128
                while mask != 0:
                    e = o32y_popc((mask & (o_m032_U32(0) - mask)) - 1)
                    mask = mask & (mask - 1)
                    p = o_m032_U32(cute.arch.shuffle_sync(e0, e))
                    tv = o_m032_U32(cute.arch.shuffle_sync(e1, e))
                    st, ln, iv = (p >> 16) & 31, (p >> 4) & 31, p & 15
                    o_m032_waitd(sb + (st // CH) * 8)
                    kk = st * 32 + ((iv >> 2) & 1) * 16 + ((iv >> 1) & 1) * 8 + (ln & 3) * 2 + (iv & 1)
                    row = ((p >> 24) & 3) * 16 + (ln >> 2) + (iv >> 3) * 8
                    wt = o_m032_asm((o_m032_F32,), 'mov.b32 $0, $1;', '=f,r', tv << 16)
                    wd = o_m032_asm((o_m032_F32,), 'mov.b32 $0, $1;', '=f,r', tv & 0xFFFF0000)
                    if lane < self.m:
                        xv = o_m032_ldh(xr + (kk >> 6) * self.xb + ((((kk >> 3) & 7) ^ (lane % 8)) << 4) + (kk & 7) * 2)
                        ca = sb + self.o_c + (lane * CS + row) * 8
                        ct, cd = o_m032_ldf2(ca)
                        o_m032_stf2(ca, ct + wt * xv, cd + wd * xv)
        else:
            sw = sb + self.o_w + warp * (CH * 768)
            cute.nvgpu.warpgroup.fence()
            for i in cutlass.range_constexpr(NC):
                gc_wait(bar + i, 0)
                dd = []
                for c in cutlass.range_constexpr(CH):
                    ub = sw + i * self.cb + c * 768
                    dd += o_m032_decode(o_m032_lds4(ub + lane * 16) + o_m032_lds2(ub + 512 + lane * 8), base4)
                cute.nvgpu.warpgroup.fence()
                for c in cutlass.range_constexpr(CH):
                    s = i * CH + c
                    d = dd[8 * c:8 * c + 8]
                    for h in cutlass.range_constexpr(2):
                        db = gc_desc(sm + self.o_x + (s // 2) * self.xb) + 2 * (2 * (s % 2) + h)
                        v = o_m032_wgmma_rs([d[2 * h], d[4 + 2 * h], d[2 * h + 1], d[5 + 2 * h]], db,
                                            tuple(acc[q] for q in range(self.m // 2)))
                        for q in cutlass.range_constexpr(self.m // 2):
                            acc[q] = v[q]
                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(1)
            cute.nvgpu.warpgroup.wait_group(0)
            gc_keep_all(acc, self.m // 2)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.ds):
            if warp < 4:
                odd = ((lane >> 2) & 1).to(o_m032_I32)
                for j in cutlass.range_constexpr(self.m // 8):
                    for h in cutlass.range_constexpr(2):
                        v = []
                        for q in (2 * h, 2 * h + 1):
                            tok = 8 * j + 2 * (lane % 4) + q % 2
                            ct, cd = o_m032_ldf2(sb + self.o_c + (tok * CS + 16 * warp + lane // 4 + 8 * h) * 8)
                            v.append((acc[4 * j + q] - cd) + ct)
                        keep = cutlass.select_(odd == 1, v[1], v[0])
                        give = cutlass.select_(odd == 1, v[0], v[1])
                        got = cute.arch.shuffle_sync_bfly(give, 4)
                        lo = cutlass.select_(odd == 1, got, keep)
                        hi = cutlass.select_(odd == 1, keep, got)
                        tok = 8 * j + 2 * (lane % 4) + odd
                        row = b * 64 + 16 * warp + 8 * h + (lane // 4) - odd
                        o_m008_st2(y.iterator.toint() + cutlass.Int64((tok * self.n + row) * 2), lo, hi)
        else:
            ost = cute.make_tensor(cute.recast_ptr(sm + self.o_x, dtype=cutlass.BFloat16), cute.make_layout(self.m * 72))
            if warp < 4:
                cv = []
                for j in cutlass.range_constexpr(self.m // 8):
                    for q in cutlass.range_constexpr(4):
                        tok = 8 * j + 2 * (lane % 4) + q % 2
                        cv.append(o_m032_ldf2(sb + self.o_c + (tok * CS + 16 * warp + lane // 4 + 8 * (q // 2)) * 8))
                for j in cutlass.range_constexpr(self.m // 8):
                    for q in cutlass.range_constexpr(4):
                        tok = 8 * j + 2 * (lane % 4) + q % 2
                        ct, cd = cv[4 * j + q]
                        ost[tok * 72 + 16 * warp + lane // 4 + 8 * (q // 2)] = ((acc[4 * j + q] - cd) + ct).to(
                            cutlass.BFloat16)
            cute.arch.sync_threads()
            for z in range(tid, self.m * 8, 32 * (4 + self.ncw)):
                t = z // 8
                ch = z % 8
                gc_copy16(sm + self.o_x + t * 144 + ch * 16, y.iterator + t * self.n + b * 64 + ch * 8)


o32y_DS, o32y_NCW = 0, 4


@gc_op
def o32y_ballot(p, *, loc=None, ip=None):
    return gc_asm('{ .reg .pred q; setp.ne.b32 q, $1, 0; vote.sync.ballot.b32 $0, q, 0xffffffff; }', '=r,r',
                  o_m032_I32(p), res=(o_m032_U32,), loc=loc, ip=ip)


@gc_op
def o32y_popc(v, *, loc=None, ip=None):
    return gc_asm('popc.b32 $0, $1;', '=r,r', o_m032_U32(v), res=(o_m032_I32,), loc=loc, ip=ip)


def o32y_build(weight, m=None, n=None, k=None, ds=None, ncw=None):
    m, n, k = 32 if m is None else int(m), 8192 if n is None else int(n), 1024 if k is None else int(k)
    if n != 8192 or k != 1024 or m not in (16, 32) or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (n, k):
        return None
    p = o_m032_f12_pack(weight.contiguous())
    if p is None:
        return None
    wb, base4 = p
    fn = cute.compile(o32y_F12(m, n, k, o32y_DS if ds is None else ds, o32y_NCW if ncw is None else ncw),
                      *o_m032_f12_args(m, n, k))
    cwb, b4 = from_dlpack(wb, assumed_align=16), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        fn(cwb, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), b4, gc_stream())
        return y
    runner.keep = wb
    return runner





pooler_m008_N, pooler_m008_K = 4096, 8192
pooler_m008_CAP = 32
pooler_m008_OPTS = "--ptxas-options=--register-usage-level=8"
pooler_m008_U32, pooler_m008_F32 = cutlass.Uint32, cutlass.Float32


def pooler_m008_iasm(ret, code, cons, *vals, loc=None, ip=None):
    return gc_llvm.inline_asm(ret, [v.ir_value(loc=loc, ip=ip) for v in vals], code, cons, loc=loc, ip=ip)


def pooler_m008_struct(n, t='i32'):
    return gc_ir.Type.parse('!llvm.struct<(' + ','.join([t] * n) + ')>')


def pooler_m008_unpack(st, n, typ, loc=None, ip=None):
    return [typ(gc_llvm.extractvalue(typ.mlir_type, st, [i], loc=loc, ip=ip)) for i in range(n)]


@gc_op
def pooler_m008_ldw(addr, pol, *, loc=None, ip=None):
    a = cutlass.Int64(addr).ir_value(loc=loc, ip=ip)
    if pol is None:
        code, cons, ops = 'ld.global.nc.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', [a]
    elif isinstance(pol, str):
        code = ('{ .reg .b64 q; createpolicy.fractional.L2::evict_first.b64 q, 1.0; '
                'ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], q; }')
        cons, ops = '=r,=r,=r,=r,l', [a]
    else:
        code = 'ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], $5;'
        cons, ops = '=r,=r,=r,=r,l,l', [a, cutlass.Uint64(pol).ir_value(loc=loc, ip=ip)]
    st = gc_llvm.inline_asm(pooler_m008_struct(4), ops, code, cons, has_side_effects=True, loc=loc, ip=ip)
    return pooler_m008_unpack(st, 4, pooler_m008_U32, loc, ip)


@gc_op
def pooler_m008_ldx(addr, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(pooler_m008_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                            'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', has_side_effects=True,
                            loc=loc, ip=ip)
    return pooler_m008_unpack(st, 4, pooler_m008_U32, loc, ip)


@gc_op
def pooler_m008_ld1(addr, *, loc=None, ip=None):
    return pooler_m008_U32(gc_llvm.inline_asm(pooler_m008_U32.mlir_type, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                                      'ld.global.nc.u32 $0, [$1];', '=r,l', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def pooler_m008_policy(*, loc=None, ip=None):
    return cutlass.Uint64(gc_llvm.inline_asm(cutlass.Uint64.mlir_type, [], 'createpolicy.fractional.L2::evict_first.b64 $0, 1.0;',
                                             '=l', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def pooler_m008_prefetch(addr, nbytes, *, loc=None, ip=None):
    gc_asm('cp.async.bulk.prefetch.L2.global [$0], $1;', 'l,r,~{memory}', cutlass.Int64(addr), cutlass.Int32(nbytes),
           loc=loc, ip=ip)


@gc_op
def pooler_m008_cut(key, *, loc=None, ip=None):
    gc_asm('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; '
           'trap; Z${:uid}: }', 'r,~{memory}', pooler_m008_U32(key), loc=loc, ip=ip)


@gc_op
def pooler_m008_rotl4(a, *, loc=None, ip=None):
    return pooler_m008_U32(pooler_m008_iasm(pooler_m008_U32.mlir_type, 'shf.l.wrap.b32 $0, $1, $1, 4;', '=r,r', a, loc=loc, ip=ip))


@gc_op
def pooler_m008_prmt(a, b, sel, *, loc=None, ip=None):
    return pooler_m008_U32(pooler_m008_iasm(pooler_m008_U32.mlir_type, f'prmt.b32 $0, $1, $2, {sel};', '=r,r,r', a, b, loc=loc, ip=ip))


@gc_op
def pooler_m008_mma(c, a, b0, b1, *, loc=None, ip=None):
    st = pooler_m008_iasm(pooler_m008_struct(4, 'f32'), 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, '
                  '{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};', '=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3', *a, b0, b1, *c,
                  loc=loc, ip=ip)
    return pooler_m008_unpack(st, 4, pooler_m008_F32, loc, ip)


@gc_op
def pooler_m008_sts4(addr, v, *, loc=None, ip=None):
    gc_asm('st.shared.v4.f32 [$0], {$1,$2,$3,$4};', 'r,f,f,f,f,~{memory}', pooler_m008_U32(addr), *v, loc=loc, ip=ip)


@gc_op
def pooler_m008_lds(addr, *, loc=None, ip=None):
    return pooler_m008_F32(gc_llvm.inline_asm(pooler_m008_F32.mlir_type, [pooler_m008_U32(addr).ir_value(loc=loc, ip=ip)], 'ld.shared.f32 $0, [$1];',
                                      '=f,r', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def pooler_m008_stg(addr, v, *, loc=None, ip=None):
    gc_asm('{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }', 'l,f,~{memory}', cutlass.Int64(addr), v,
           loc=loc, ip=ip)


def pooler_m008_patch_asm(u):
    s = ['{', '.reg .pred p, h;', '.reg .b32 t, rg, xr, me;', 'mov.b32 me, $18;', 'L${:uid}:', 'shr.u32 t, $17, 26;',
         f'setp.ne.u32 p, t, {u};', '@p bra D${:uid};', 'bfe.u32 t, $17, 21, 5;', 'mov.u32 rg, %laneid;',
         'setp.eq.u32 p, t, rg;', 'bfe.u32 rg, $17, 17, 4;', 'and.b32 xr, $17, 127;', 'shl.b32 xr, xr, 8;',
         'and.b32 t, $17, 65536;', 'setp.ne.u32 h, t, 0;', '@h shl.b32 xr, xr, 16;', 'selp.b32 xr, xr, 0, p;']
    for r in range(16):
        s += [f'setp.eq.u32 p, rg, {r};', f'@p xor.b32 ${r}, ${r}, xr;']
    s += ['add.u32 $16, $16, 1;', 'setp.lt.u32 p, $16, 32;', 'shfl.sync.idx.b32 $17, me, $16, 31, -1;',
          '@!p mov.b32 $17, -1;', 'bra L${:uid};', 'D${:uid}:', '}']
    return '\n'.join(s)


@gc_op
def pooler_m008_patch(a, ep, nxt, my_e, u, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(pooler_m008_struct(18), [v.ir_value(loc=loc, ip=ip) for v in (my_e, *a, ep, nxt)],
                            pooler_m008_patch_asm(u), ','.join(['=r'] * 18 + ['r'] + [str(i) for i in range(18)]),
                            has_side_effects=True, loc=loc, ip=ip)
    v = pooler_m008_unpack(st, 18, pooler_m008_U32, loc, ip)
    return v[:16], v[16], v[17]


class pooler_m008_Gemv:

    def __init__(self, cfg):
        self.mt, self.wr, self.wk, self.st, self.minb, self.ev, self.pf, self.xa, self.cut = cfg[:9]
        self.n, self.k = cfg[9:11] if len(cfg) > 9 else (pooler_m008_N, pooler_m008_K)
        self.nw = self.wr * self.wk
        self.nt = 32 * self.nw
        self.ku = self.k // (64 * self.wk)
        self.ctas = self.n // (16 * self.wr)
        assert self.n % (16 * self.wr) == 0 and self.k % (64 * self.wk) == 0 and self.ku < 63
        self.g = self.ctas * self.nw
        self.ni = self.wr * self.mt * 32
        self.smem = self.wk * self.ni * 16

    def xfrags(self, xbase, s):
        return [pooler_m008_ldx(xbase + (n * 8 * self.k + s * 64) * 2 + h * 16) for n in range(self.mt) for h in range(2)]

    @cute.jit
    def __call__(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32,
                 stream: cuda.CUstream):
        bounds = {'min_blocks_per_mp': self.minb} if self.minb else {}
        self.kernel(wb, x, y, esc, base4).launch(grid=(self.ctas, 1, 1), block=(self.nt, 1, 1),
                                                 max_number_threads=(self.nt, 1, 1), smem=self.smem, stream=stream,
                                                 **bounds)

    @cute.kernel
    def kernel(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        wri = warp % self.wr
        wki = warp // self.wr
        gw = cta * self.nw + warp
        ustep = self.g * 1536
        wbase = wb.iterator.toint() + cutlass.Int64(gw * 1536 + lane * 16)
        xbase = x.iterator.toint() + cutlass.Int64(((lane >> 2) * self.k + wki * (self.ku * 64) + (lane & 3) * 16) * 2)
        pol = pooler_m008_policy() if cutlass.const_expr(self.ev == 1) else ('inline' if cutlass.const_expr(self.ev == 2) else None)
        if cutlass.const_expr(self.pf > 0):
            if tid == 0:
                cbase = wb.iterator.toint() + cutlass.Int64(cta * (self.nw * 1536))
                for ps in cutlass.range_constexpr(self.st, min(self.ku, self.st + self.pf)):
                    pooler_m008_prefetch(cbase + ps * ustep, self.nw * 1536)
        my_e = pooler_m008_ld1(esc.iterator.toint() + cutlass.Int64((gw * 32 + lane) * 4))
        W, X = {}, {}

        def load_w(s):
            W[s] = [pooler_m008_ldw(wbase + s * ustep + l * 512, pol) for l in range(3)]

        def load_x(s):
            X[s] = self.xfrags(xbase, s)

        for s in cutlass.range_constexpr(self.st):
            if cutlass.const_expr(self.xa):
                load_x(s)
            load_w(s)
            if cutlass.const_expr(self.cut):
                pooler_m008_cut(base4)
        acc = [pooler_m008_F32(0.0)] * (4 * self.mt)
        ep = pooler_m008_U32(0)
        nxt = pooler_m008_U32(cute.arch.shuffle_sync(my_e, 0))
        for s in cutlass.range_constexpr(self.ku):
            lw, cw = W[s][0] + W[s][1], W[s][2]
            a = []
            for q in cutlass.range_constexpr(4):
                h0 = (cw[q] & pooler_m008_U32(0x87878787)) + base4
                h1 = (pooler_m008_rotl4(cw[q]) & pooler_m008_U32(0x87878787)) + base4
                a += [pooler_m008_prmt(lw[2 * q], h0, 0x5140), pooler_m008_prmt(lw[2 * q], h0, 0x7362),
                      pooler_m008_prmt(lw[2 * q + 1], h1, 0x5140), pooler_m008_prmt(lw[2 * q + 1], h1, 0x7362)]
            if cutlass.const_expr(not self.xa):
                load_x(s)
            if cutlass.const_expr(s + self.st < self.ku):
                if cutlass.const_expr(self.xa):
                    load_x(s + self.st)
                load_w(s + self.st)
                if cutlass.const_expr(self.cut):
                    pooler_m008_cut(base4)
                if cutlass.const_expr(self.pf > 0):
                    if tid == 0:
                        if cutlass.const_expr(s + self.st + self.pf < self.ku):
                            pooler_m008_prefetch(wb.iterator.toint() + cutlass.Int64(cta * (self.nw * 1536))
                                         + (s + self.st + self.pf) * ustep, self.nw * 1536)
            a, ep, nxt = pooler_m008_patch(a, ep, nxt, my_e, s)
            xs = X[s]
            for n in cutlass.range_constexpr(self.mt):
                b = xs[2 * n] + xs[2 * n + 1]
                c = acc[4 * n:4 * n + 4]
                for q in cutlass.range_constexpr(4):
                    c = pooler_m008_mma(c, a[4 * q:4 * q + 4], b[2 * q], b[2 * q + 1])
                acc[4 * n:4 * n + 4] = c
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=16)
        sb = pooler_m008_U32(sm.toint())
        for n in cutlass.range_constexpr(self.mt):
            pooler_m008_sts4(sb + pooler_m008_U32((wki * self.ni + (wri * self.mt + n) * 32 + lane) * 16), acc[4 * n:4 * n + 4])
        cute.arch.sync_threads()
        for i0 in cutlass.range_constexpr(0, self.ni * 4, self.nt):
            i = tid + i0
            if i < self.ni * 4:
                v = pooler_m008_lds(sb + pooler_m008_U32(i * 4))
                for p in cutlass.range_constexpr(1, self.wk):
                    v = v + pooler_m008_lds(sb + pooler_m008_U32((p * self.ni * 4 + i) * 4))
                e_slot, e_c = i >> 2, i & 3
                e_ln, e_rest = e_slot & 31, e_slot >> 5
                e_n, e_wr = e_rest % self.mt, e_rest // self.mt
                row = (cta * self.wr + e_wr) * 16 + (e_ln >> 2) + 8 * (e_c >> 1)
                tok = e_n * 8 + 2 * (e_ln & 3) + (e_c & 1)
                pooler_m008_stg(y.iterator.toint() + cutlass.Int64((tok * self.n + row) * 2), v)


def pooler_m008_pack(w, cfg):
    op = pooler_m008_Gemv(cfg)
    n, k = op.n, op.k
    assert tuple(w.shape) == (n, k)
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)
    hi7 = (v >> 8) & 127
    hist = torch.bincount(hi7.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = hi7 - base
    inwin = (d >= 0) & (d < 8)
    f = (torch.where(inwin, d, torch.zeros_like(d)) | (((v >> 15) & 1) << 7)).long().view(n // 16, k // 64, 32, 4, 2, 4)
    sh = torch.arange(4, device=w.device).long() * 8
    lo4, hi4 = (f[..., 0, :] << sh).sum(-1), (f[..., 1, :] << sh).sum(-1)
    code = (lo4 | (((hi4 >> 4) | (hi4 << 28)) & 0xFFFFFFFF)).to(torch.int64)
    code = torch.where(code >= 2 ** 31, code - 2 ** 32, code).to(torch.int32).contiguous().view(torch.uint8)
    lo = (v & 255).to(torch.uint8)
    units = torch.stack([lo[..., :16], lo[..., 16:], code.view(n // 16, k // 64, 32, 16)], dim=2).reshape(n // 16, k // 64, 1536)
    s_i = torch.arange(op.ku, device=w.device).view(op.ku, 1)
    gw = torch.arange(op.g, device=w.device).view(1, op.g)
    cta, warp = gw // op.nw, gw % op.nw
    rt = cta * op.wr + warp % op.wr
    ch = (warp // op.wr) * op.ku + s_i
    stream = units[rt.expand(op.ku, op.g).reshape(-1), ch.reshape(-1)].contiguous().view(-1)
    esc = torch.full((op.g, pooler_m008_CAP), -1, dtype=torch.int64, device=w.device)
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    if er.numel():
        e_gw = (er // op.wr) * op.nw + (ec // op.ku) * op.wr + er % op.wr
        e_s = ec % op.ku
        order = torch.argsort(e_gw * 64 + e_s)
        e_gw, e_s, el, ev, x7 = e_gw[order], e_s[order], el[order], ev[order], (hi7[er, ec, el, ev] ^ base)[order]
        cnt = torch.bincount(e_gw, minlength=op.g)
        if int(cnt.max()) > pooler_m008_CAP:
            return None
        rank = torch.arange(e_gw.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[e_gw]
        esc[e_gw, rank] = e_s << 26 | el << 21 | (ev >> 1) << 17 | (ev & 1) << 16 | x7
    esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).to(torch.int32).view(-1).contiguous()
    return stream, esc, base * 0x01010101


def pooler_m008_compile(op):
    return cute.compile(op, gc_fake(cutlass.Uint8, (op.n * op.k * 3 // 2,)), gc_fake(cutlass.BFloat16, (op.mt * 8, op.k)),
                        gc_fake(cutlass.BFloat16, (op.mt * 8, op.n)), gc_fake(cutlass.Int32, (op.g * pooler_m008_CAP,)),
                        cutlass.Uint32(0), cuda.CUstream(0), options=pooler_m008_OPTS)


def pooler_m008_build(weight, m, cfg, cls=None):
    op = (cls or pooler_m008_Gemv)(cfg)
    if m != op.mt * 8 or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (op.n, op.k):
        return None
    packed = pooler_m008_pack(weight, cfg)
    if packed is None:
        return None
    stream, esc, base4 = packed
    fn = pooler_m008_compile(op)
    cs, ce, b4 = from_dlpack(stream, assumed_align=16), from_dlpack(esc, assumed_align=16), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((m, op.n), dtype=torch.bfloat16, device=x.device)
        fn(cs, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), ce, b4,
           cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner.held = (stream, esc)
    return runner

pooler_m008_CFG = (1, 2, 16, 1, 1, 0, 0, 0, 0)


def pooler_m008_entry(weight, m=None, n=None, k=None):
    if (m, n, k) != (8, pooler_m008_N, pooler_m008_K):
        return None
    return pooler_m008_build(weight, 8, pooler_m008_CFG)





pooler_m016_N, pooler_m016_K = 4096, 8192
pooler_m016_CAP = 32
pooler_m016_OPTS = "--ptxas-options=--register-usage-level=8"
pooler_m016_U32, pooler_m016_F32 = cutlass.Uint32, cutlass.Float32


def pooler_m016_iasm(ret, code, cons, *vals, loc=None, ip=None):
    return gc_llvm.inline_asm(ret, [v.ir_value(loc=loc, ip=ip) for v in vals], code, cons, loc=loc, ip=ip)


def pooler_m016_struct(n, t='i32'):
    return gc_ir.Type.parse('!llvm.struct<(' + ','.join([t] * n) + ')>')


def pooler_m016_unpack(st, n, typ, loc=None, ip=None):
    return [typ(gc_llvm.extractvalue(typ.mlir_type, st, [i], loc=loc, ip=ip)) for i in range(n)]


@gc_op
def pooler_m016_ldw(addr, pol, *, loc=None, ip=None):
    a = cutlass.Int64(addr).ir_value(loc=loc, ip=ip)
    if pol is None:
        code, cons, ops = 'ld.global.nc.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', [a]
    elif isinstance(pol, str):
        code = ('{ .reg .b64 q; createpolicy.fractional.L2::evict_first.b64 q, 1.0; '
                'ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], q; }')
        cons, ops = '=r,=r,=r,=r,l', [a]
    else:
        code = 'ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], $5;'
        cons, ops = '=r,=r,=r,=r,l,l', [a, cutlass.Uint64(pol).ir_value(loc=loc, ip=ip)]
    st = gc_llvm.inline_asm(pooler_m016_struct(4), ops, code, cons, has_side_effects=True, loc=loc, ip=ip)
    return pooler_m016_unpack(st, 4, pooler_m016_U32, loc, ip)


@gc_op
def pooler_m016_ldx(addr, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(pooler_m016_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                            'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', has_side_effects=True,
                            loc=loc, ip=ip)
    return pooler_m016_unpack(st, 4, pooler_m016_U32, loc, ip)


@gc_op
def pooler_m016_ld1(addr, *, loc=None, ip=None):
    return pooler_m016_U32(gc_llvm.inline_asm(pooler_m016_U32.mlir_type, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                                      'ld.global.nc.u32 $0, [$1];', '=r,l', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def pooler_m016_policy(*, loc=None, ip=None):
    return cutlass.Uint64(gc_llvm.inline_asm(cutlass.Uint64.mlir_type, [], 'createpolicy.fractional.L2::evict_first.b64 $0, 1.0;',
                                             '=l', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def pooler_m016_prefetch(addr, nbytes, *, loc=None, ip=None):
    gc_asm('cp.async.bulk.prefetch.L2.global [$0], $1;', 'l,r,~{memory}', cutlass.Int64(addr), cutlass.Int32(nbytes),
           loc=loc, ip=ip)


@gc_op
def pooler_m016_cut(key, *, loc=None, ip=None):
    gc_asm('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; '
           'trap; Z${:uid}: }', 'r,~{memory}', pooler_m016_U32(key), loc=loc, ip=ip)


@gc_op
def pooler_m016_rotl4(a, *, loc=None, ip=None):
    return pooler_m016_U32(pooler_m016_iasm(pooler_m016_U32.mlir_type, 'shf.l.wrap.b32 $0, $1, $1, 4;', '=r,r', a, loc=loc, ip=ip))


@gc_op
def pooler_m016_prmt(a, b, sel, *, loc=None, ip=None):
    return pooler_m016_U32(pooler_m016_iasm(pooler_m016_U32.mlir_type, f'prmt.b32 $0, $1, $2, {sel};', '=r,r,r', a, b, loc=loc, ip=ip))


@gc_op
def pooler_m016_mma(c, a, b0, b1, *, loc=None, ip=None):
    st = pooler_m016_iasm(pooler_m016_struct(4, 'f32'), 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, '
                  '{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};', '=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3', *a, b0, b1, *c,
                  loc=loc, ip=ip)
    return pooler_m016_unpack(st, 4, pooler_m016_F32, loc, ip)


@gc_op
def pooler_m016_sts4(addr, v, *, loc=None, ip=None):
    gc_asm('st.shared.v4.f32 [$0], {$1,$2,$3,$4};', 'r,f,f,f,f,~{memory}', pooler_m016_U32(addr), *v, loc=loc, ip=ip)


@gc_op
def pooler_m016_lds(addr, *, loc=None, ip=None):
    return pooler_m016_F32(gc_llvm.inline_asm(pooler_m016_F32.mlir_type, [pooler_m016_U32(addr).ir_value(loc=loc, ip=ip)], 'ld.shared.f32 $0, [$1];',
                                      '=f,r', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def pooler_m016_stg(addr, v, *, loc=None, ip=None):
    gc_asm('{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }', 'l,f,~{memory}', cutlass.Int64(addr), v,
           loc=loc, ip=ip)


def pooler_m016_patch_asm(u):
    s = ['{', '.reg .pred p, h;', '.reg .b32 t, rg, xr, me;', 'mov.b32 me, $18;', 'L${:uid}:', 'shr.u32 t, $17, 26;',
         f'setp.ne.u32 p, t, {u};', '@p bra D${:uid};', 'bfe.u32 t, $17, 21, 5;', 'mov.u32 rg, %laneid;',
         'setp.eq.u32 p, t, rg;', 'bfe.u32 rg, $17, 17, 4;', 'and.b32 xr, $17, 127;', 'shl.b32 xr, xr, 8;',
         'and.b32 t, $17, 65536;', 'setp.ne.u32 h, t, 0;', '@h shl.b32 xr, xr, 16;', 'selp.b32 xr, xr, 0, p;']
    for r in range(16):
        s += [f'setp.eq.u32 p, rg, {r};', f'@p xor.b32 ${r}, ${r}, xr;']
    s += ['add.u32 $16, $16, 1;', 'setp.lt.u32 p, $16, 32;', 'shfl.sync.idx.b32 $17, me, $16, 31, -1;',
          '@!p mov.b32 $17, -1;', 'bra L${:uid};', 'D${:uid}:', '}']
    return '\n'.join(s)


@gc_op
def pooler_m016_patch(a, ep, nxt, my_e, u, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(pooler_m016_struct(18), [v.ir_value(loc=loc, ip=ip) for v in (my_e, *a, ep, nxt)],
                            pooler_m016_patch_asm(u), ','.join(['=r'] * 18 + ['r'] + [str(i) for i in range(18)]),
                            has_side_effects=True, loc=loc, ip=ip)
    v = pooler_m016_unpack(st, 18, pooler_m016_U32, loc, ip)
    return v[:16], v[16], v[17]


class pooler_m016_Gemv:

    def __init__(self, cfg):
        self.mt, self.wr, self.wk, self.st, self.minb, self.ev, self.pf, self.xa, self.cut = cfg[:9]
        self.n, self.k = cfg[9:11] if len(cfg) > 9 else (pooler_m016_N, pooler_m016_K)
        self.nw = self.wr * self.wk
        self.nt = 32 * self.nw
        self.ku = self.k // (64 * self.wk)
        self.ctas = self.n // (16 * self.wr)
        assert self.n % (16 * self.wr) == 0 and self.k % (64 * self.wk) == 0 and self.ku < 63
        self.g = self.ctas * self.nw
        self.ni = self.wr * self.mt * 32
        self.smem = self.wk * self.ni * 16

    def xfrags(self, xbase, s):
        return [pooler_m016_ldx(xbase + (n * 8 * self.k + s * 64) * 2 + h * 16) for n in range(self.mt) for h in range(2)]

    @cute.jit
    def __call__(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32,
                 stream: cuda.CUstream):
        bounds = {'min_blocks_per_mp': self.minb} if self.minb else {}
        self.kernel(wb, x, y, esc, base4).launch(grid=(self.ctas, 1, 1), block=(self.nt, 1, 1),
                                                 max_number_threads=(self.nt, 1, 1), smem=self.smem, stream=stream,
                                                 **bounds)

    @cute.kernel
    def kernel(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        wri = warp % self.wr
        wki = warp // self.wr
        gw = cta * self.nw + warp
        ustep = self.g * 1536
        wbase = wb.iterator.toint() + cutlass.Int64(gw * 1536 + lane * 16)
        xbase = x.iterator.toint() + cutlass.Int64(((lane >> 2) * self.k + wki * (self.ku * 64) + (lane & 3) * 16) * 2)
        pol = pooler_m016_policy() if cutlass.const_expr(self.ev == 1) else ('inline' if cutlass.const_expr(self.ev == 2) else None)
        if cutlass.const_expr(self.pf > 0):
            if tid == 0:
                cbase = wb.iterator.toint() + cutlass.Int64(cta * (self.nw * 1536))
                for ps in cutlass.range_constexpr(self.st, min(self.ku, self.st + self.pf)):
                    pooler_m016_prefetch(cbase + ps * ustep, self.nw * 1536)
        my_e = pooler_m016_ld1(esc.iterator.toint() + cutlass.Int64((gw * 32 + lane) * 4))
        W, X = {}, {}

        def load_w(s):
            W[s] = [pooler_m016_ldw(wbase + s * ustep + l * 512, pol) for l in range(3)]

        def load_x(s):
            X[s] = self.xfrags(xbase, s)

        for s in cutlass.range_constexpr(self.st):
            if cutlass.const_expr(self.xa):
                load_x(s)
            load_w(s)
            if cutlass.const_expr(self.cut):
                pooler_m016_cut(base4)
        acc = [pooler_m016_F32(0.0)] * (4 * self.mt)
        ep = pooler_m016_U32(0)
        nxt = pooler_m016_U32(cute.arch.shuffle_sync(my_e, 0))
        for s in cutlass.range_constexpr(self.ku):
            lw, cw = W[s][0] + W[s][1], W[s][2]
            a = []
            for q in cutlass.range_constexpr(4):
                h0 = (cw[q] & pooler_m016_U32(0x87878787)) + base4
                h1 = (pooler_m016_rotl4(cw[q]) & pooler_m016_U32(0x87878787)) + base4
                a += [pooler_m016_prmt(lw[2 * q], h0, 0x5140), pooler_m016_prmt(lw[2 * q], h0, 0x7362),
                      pooler_m016_prmt(lw[2 * q + 1], h1, 0x5140), pooler_m016_prmt(lw[2 * q + 1], h1, 0x7362)]
            if cutlass.const_expr(not self.xa):
                load_x(s)
            if cutlass.const_expr(s + self.st < self.ku):
                if cutlass.const_expr(self.xa):
                    load_x(s + self.st)
                load_w(s + self.st)
                if cutlass.const_expr(self.cut):
                    pooler_m016_cut(base4)
                if cutlass.const_expr(self.pf > 0):
                    if tid == 0:
                        if cutlass.const_expr(s + self.st + self.pf < self.ku):
                            pooler_m016_prefetch(wb.iterator.toint() + cutlass.Int64(cta * (self.nw * 1536))
                                         + (s + self.st + self.pf) * ustep, self.nw * 1536)
            a, ep, nxt = pooler_m016_patch(a, ep, nxt, my_e, s)
            xs = X[s]
            for n in cutlass.range_constexpr(self.mt):
                b = xs[2 * n] + xs[2 * n + 1]
                c = acc[4 * n:4 * n + 4]
                for q in cutlass.range_constexpr(4):
                    c = pooler_m016_mma(c, a[4 * q:4 * q + 4], b[2 * q], b[2 * q + 1])
                acc[4 * n:4 * n + 4] = c
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=16)
        sb = pooler_m016_U32(sm.toint())
        for n in cutlass.range_constexpr(self.mt):
            pooler_m016_sts4(sb + pooler_m016_U32((wki * self.ni + (wri * self.mt + n) * 32 + lane) * 16), acc[4 * n:4 * n + 4])
        cute.arch.sync_threads()
        for i0 in cutlass.range_constexpr(0, self.ni * 4, self.nt):
            i = tid + i0
            if i < self.ni * 4:
                v = pooler_m016_lds(sb + pooler_m016_U32(i * 4))
                for p in cutlass.range_constexpr(1, self.wk):
                    v = v + pooler_m016_lds(sb + pooler_m016_U32((p * self.ni * 4 + i) * 4))
                e_slot, e_c = i >> 2, i & 3
                e_ln, e_rest = e_slot & 31, e_slot >> 5
                e_n, e_wr = e_rest % self.mt, e_rest // self.mt
                row = (cta * self.wr + e_wr) * 16 + (e_ln >> 2) + 8 * (e_c >> 1)
                tok = e_n * 8 + 2 * (e_ln & 3) + (e_c & 1)
                pooler_m016_stg(y.iterator.toint() + cutlass.Int64((tok * self.n + row) * 2), v)


def pooler_m016_pack(w, cfg):
    op = pooler_m016_Gemv(cfg)
    n, k = op.n, op.k
    assert tuple(w.shape) == (n, k)
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)
    hi7 = (v >> 8) & 127
    hist = torch.bincount(hi7.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = hi7 - base
    inwin = (d >= 0) & (d < 8)
    f = (torch.where(inwin, d, torch.zeros_like(d)) | (((v >> 15) & 1) << 7)).long().view(n // 16, k // 64, 32, 4, 2, 4)
    sh = torch.arange(4, device=w.device).long() * 8
    lo4, hi4 = (f[..., 0, :] << sh).sum(-1), (f[..., 1, :] << sh).sum(-1)
    code = (lo4 | (((hi4 >> 4) | (hi4 << 28)) & 0xFFFFFFFF)).to(torch.int64)
    code = torch.where(code >= 2 ** 31, code - 2 ** 32, code).to(torch.int32).contiguous().view(torch.uint8)
    lo = (v & 255).to(torch.uint8)
    units = torch.stack([lo[..., :16], lo[..., 16:], code.view(n // 16, k // 64, 32, 16)], dim=2).reshape(n // 16, k // 64, 1536)
    s_i = torch.arange(op.ku, device=w.device).view(op.ku, 1)
    gw = torch.arange(op.g, device=w.device).view(1, op.g)
    cta, warp = gw // op.nw, gw % op.nw
    rt = cta * op.wr + warp % op.wr
    ch = (warp // op.wr) * op.ku + s_i
    stream = units[rt.expand(op.ku, op.g).reshape(-1), ch.reshape(-1)].contiguous().view(-1)
    esc = torch.full((op.g, pooler_m016_CAP), -1, dtype=torch.int64, device=w.device)
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    if er.numel():
        e_gw = (er // op.wr) * op.nw + (ec // op.ku) * op.wr + er % op.wr
        e_s = ec % op.ku
        order = torch.argsort(e_gw * 64 + e_s)
        e_gw, e_s, el, ev, x7 = e_gw[order], e_s[order], el[order], ev[order], (hi7[er, ec, el, ev] ^ base)[order]
        cnt = torch.bincount(e_gw, minlength=op.g)
        if int(cnt.max()) > pooler_m016_CAP:
            return None
        rank = torch.arange(e_gw.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[e_gw]
        esc[e_gw, rank] = e_s << 26 | el << 21 | (ev >> 1) << 17 | (ev & 1) << 16 | x7
    esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).to(torch.int32).view(-1).contiguous()
    return stream, esc, base * 0x01010101


def pooler_m016_compile(op):
    return cute.compile(op, gc_fake(cutlass.Uint8, (op.n * op.k * 3 // 2,)), gc_fake(cutlass.BFloat16, (op.mt * 8, op.k)),
                        gc_fake(cutlass.BFloat16, (op.mt * 8, op.n)), gc_fake(cutlass.Int32, (op.g * pooler_m016_CAP,)),
                        cutlass.Uint32(0), cuda.CUstream(0), options=pooler_m016_OPTS)


def pooler_m016_build(weight, m, cfg, cls=None):
    op = (cls or pooler_m016_Gemv)(cfg)
    if m != op.mt * 8 or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (op.n, op.k):
        return None
    packed = pooler_m016_pack(weight, cfg)
    if packed is None:
        return None
    stream, esc, base4 = packed
    fn = pooler_m016_compile(op)
    cs, ce, b4 = from_dlpack(stream, assumed_align=16), from_dlpack(esc, assumed_align=16), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((m, op.n), dtype=torch.bfloat16, device=x.device)
        fn(cs, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), ce, b4,
           cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner.held = (stream, esc)
    return runner

pooler_m016_CFG = (2, 1, 16, 1, 2, 0, 0, 0, 0)


def pooler_m016_entry(weight, m=None, n=None, k=None):
    if (m, n, k) != (16, pooler_m016_N, pooler_m016_K):
        return None
    return pooler_m016_build(weight, 16, pooler_m016_CFG)





qkv_gate_m008_N, qkv_gate_m008_K = 2304, 8192
qkv_gate_m008_CAP = 32
qkv_gate_m008_OPTS = "--ptxas-options=--register-usage-level=8"
qkv_gate_m008_U32, qkv_gate_m008_F32 = cutlass.Uint32, cutlass.Float32


def qkv_gate_m008_iasm(ret, code, cons, *vals, loc=None, ip=None):
    return gc_llvm.inline_asm(ret, [v.ir_value(loc=loc, ip=ip) for v in vals], code, cons, loc=loc, ip=ip)


def qkv_gate_m008_struct(n, t='i32'):
    return gc_ir.Type.parse('!llvm.struct<(' + ','.join([t] * n) + ')>')


def qkv_gate_m008_unpack(st, n, typ, loc=None, ip=None):
    return [typ(gc_llvm.extractvalue(typ.mlir_type, st, [i], loc=loc, ip=ip)) for i in range(n)]


@gc_op
def qkv_gate_m008_ldw(addr, pol, *, loc=None, ip=None):
    a = cutlass.Int64(addr).ir_value(loc=loc, ip=ip)
    if pol is None:
        code, cons, ops = 'ld.global.nc.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', [a]
    elif isinstance(pol, str):
        code = ('{ .reg .b64 q; createpolicy.fractional.L2::evict_first.b64 q, 1.0; '
                'ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], q; }')
        cons, ops = '=r,=r,=r,=r,l', [a]
    else:
        code = 'ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], $5;'
        cons, ops = '=r,=r,=r,=r,l,l', [a, cutlass.Uint64(pol).ir_value(loc=loc, ip=ip)]
    st = gc_llvm.inline_asm(qkv_gate_m008_struct(4), ops, code, cons, has_side_effects=True, loc=loc, ip=ip)
    return qkv_gate_m008_unpack(st, 4, qkv_gate_m008_U32, loc, ip)


@gc_op
def qkv_gate_m008_ldx(addr, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(qkv_gate_m008_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                            'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', has_side_effects=True,
                            loc=loc, ip=ip)
    return qkv_gate_m008_unpack(st, 4, qkv_gate_m008_U32, loc, ip)


@gc_op
def qkv_gate_m008_ld1(addr, *, loc=None, ip=None):
    return qkv_gate_m008_U32(gc_llvm.inline_asm(qkv_gate_m008_U32.mlir_type, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                                      'ld.global.nc.u32 $0, [$1];', '=r,l', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def qkv_gate_m008_policy(*, loc=None, ip=None):
    return cutlass.Uint64(gc_llvm.inline_asm(cutlass.Uint64.mlir_type, [], 'createpolicy.fractional.L2::evict_first.b64 $0, 1.0;',
                                             '=l', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def qkv_gate_m008_prefetch(addr, nbytes, *, loc=None, ip=None):
    gc_asm('cp.async.bulk.prefetch.L2.global [$0], $1;', 'l,r,~{memory}', cutlass.Int64(addr), cutlass.Int32(nbytes),
           loc=loc, ip=ip)


@gc_op
def qkv_gate_m008_cut(key, *, loc=None, ip=None):
    gc_asm('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; '
           'trap; Z${:uid}: }', 'r,~{memory}', qkv_gate_m008_U32(key), loc=loc, ip=ip)


@gc_op
def qkv_gate_m008_rotl4(a, *, loc=None, ip=None):
    return qkv_gate_m008_U32(qkv_gate_m008_iasm(qkv_gate_m008_U32.mlir_type, 'shf.l.wrap.b32 $0, $1, $1, 4;', '=r,r', a, loc=loc, ip=ip))


@gc_op
def qkv_gate_m008_prmt(a, b, sel, *, loc=None, ip=None):
    return qkv_gate_m008_U32(qkv_gate_m008_iasm(qkv_gate_m008_U32.mlir_type, f'prmt.b32 $0, $1, $2, {sel};', '=r,r,r', a, b, loc=loc, ip=ip))


@gc_op
def qkv_gate_m008_mma(c, a, b0, b1, *, loc=None, ip=None):
    st = qkv_gate_m008_iasm(qkv_gate_m008_struct(4, 'f32'), 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, '
                  '{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};', '=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3', *a, b0, b1, *c,
                  loc=loc, ip=ip)
    return qkv_gate_m008_unpack(st, 4, qkv_gate_m008_F32, loc, ip)


@gc_op
def qkv_gate_m008_sts4(addr, v, *, loc=None, ip=None):
    gc_asm('st.shared.v4.f32 [$0], {$1,$2,$3,$4};', 'r,f,f,f,f,~{memory}', qkv_gate_m008_U32(addr), *v, loc=loc, ip=ip)


@gc_op
def qkv_gate_m008_lds(addr, *, loc=None, ip=None):
    return qkv_gate_m008_F32(gc_llvm.inline_asm(qkv_gate_m008_F32.mlir_type, [qkv_gate_m008_U32(addr).ir_value(loc=loc, ip=ip)], 'ld.shared.f32 $0, [$1];',
                                      '=f,r', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def qkv_gate_m008_stg(addr, v, *, loc=None, ip=None):
    gc_asm('{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }', 'l,f,~{memory}', cutlass.Int64(addr), v,
           loc=loc, ip=ip)


def qkv_gate_m008_patch_asm(u):
    s = ['{', '.reg .pred p, h;', '.reg .b32 t, rg, xr, me;', 'mov.b32 me, $18;', 'L${:uid}:', 'shr.u32 t, $17, 26;',
         f'setp.ne.u32 p, t, {u};', '@p bra D${:uid};', 'bfe.u32 t, $17, 21, 5;', 'mov.u32 rg, %laneid;',
         'setp.eq.u32 p, t, rg;', 'bfe.u32 rg, $17, 17, 4;', 'and.b32 xr, $17, 127;', 'shl.b32 xr, xr, 8;',
         'and.b32 t, $17, 65536;', 'setp.ne.u32 h, t, 0;', '@h shl.b32 xr, xr, 16;', 'selp.b32 xr, xr, 0, p;']
    for r in range(16):
        s += [f'setp.eq.u32 p, rg, {r};', f'@p xor.b32 ${r}, ${r}, xr;']
    s += ['add.u32 $16, $16, 1;', 'setp.lt.u32 p, $16, 32;', 'shfl.sync.idx.b32 $17, me, $16, 31, -1;',
          '@!p mov.b32 $17, -1;', 'bra L${:uid};', 'D${:uid}:', '}']
    return '\n'.join(s)


@gc_op
def qkv_gate_m008_patch(a, ep, nxt, my_e, u, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(qkv_gate_m008_struct(18), [v.ir_value(loc=loc, ip=ip) for v in (my_e, *a, ep, nxt)],
                            qkv_gate_m008_patch_asm(u), ','.join(['=r'] * 18 + ['r'] + [str(i) for i in range(18)]),
                            has_side_effects=True, loc=loc, ip=ip)
    v = qkv_gate_m008_unpack(st, 18, qkv_gate_m008_U32, loc, ip)
    return v[:16], v[16], v[17]


class qkv_gate_m008_Gemv:

    def __init__(self, cfg):
        self.mt, self.wr, self.wk, self.st, self.minb, self.ev, self.pf, self.xa, self.cut = cfg[:9]
        self.n, self.k = cfg[9:11] if len(cfg) > 9 else (qkv_gate_m008_N, qkv_gate_m008_K)
        self.nw = self.wr * self.wk
        self.nt = 32 * self.nw
        self.ku = self.k // (64 * self.wk)
        self.ctas = self.n // (16 * self.wr)
        assert self.n % (16 * self.wr) == 0 and self.k % (64 * self.wk) == 0 and self.ku < 63
        self.g = self.ctas * self.nw
        self.ni = self.wr * self.mt * 32
        self.smem = self.wk * self.ni * 16

    def xfrags(self, xbase, s):
        return [qkv_gate_m008_ldx(xbase + (n * 8 * self.k + s * 64) * 2 + h * 16) for n in range(self.mt) for h in range(2)]

    @cute.jit
    def __call__(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32,
                 stream: cuda.CUstream):
        bounds = {'min_blocks_per_mp': self.minb} if self.minb else {}
        self.kernel(wb, x, y, esc, base4).launch(grid=(self.ctas, 1, 1), block=(self.nt, 1, 1),
                                                 max_number_threads=(self.nt, 1, 1), smem=self.smem, stream=stream,
                                                 **bounds)

    @cute.kernel
    def kernel(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        wri = warp % self.wr
        wki = warp // self.wr
        gw = cta * self.nw + warp
        ustep = self.g * 1536
        wbase = wb.iterator.toint() + cutlass.Int64(gw * 1536 + lane * 16)
        xbase = x.iterator.toint() + cutlass.Int64(((lane >> 2) * self.k + wki * (self.ku * 64) + (lane & 3) * 16) * 2)
        pol = qkv_gate_m008_policy() if cutlass.const_expr(self.ev == 1) else ('inline' if cutlass.const_expr(self.ev == 2) else None)
        if cutlass.const_expr(self.pf > 0):
            if tid == 0:
                cbase = wb.iterator.toint() + cutlass.Int64(cta * (self.nw * 1536))
                for ps in cutlass.range_constexpr(self.st, min(self.ku, self.st + self.pf)):
                    qkv_gate_m008_prefetch(cbase + ps * ustep, self.nw * 1536)
        my_e = qkv_gate_m008_ld1(esc.iterator.toint() + cutlass.Int64((gw * 32 + lane) * 4))
        W, X = {}, {}

        def load_w(s):
            W[s] = [qkv_gate_m008_ldw(wbase + s * ustep + l * 512, pol) for l in range(3)]

        def load_x(s):
            X[s] = self.xfrags(xbase, s)

        for s in cutlass.range_constexpr(self.st):
            if cutlass.const_expr(self.xa):
                load_x(s)
            load_w(s)
            if cutlass.const_expr(self.cut):
                qkv_gate_m008_cut(base4)
        acc = [qkv_gate_m008_F32(0.0)] * (4 * self.mt)
        ep = qkv_gate_m008_U32(0)
        nxt = qkv_gate_m008_U32(cute.arch.shuffle_sync(my_e, 0))
        for s in cutlass.range_constexpr(self.ku):
            lw, cw = W[s][0] + W[s][1], W[s][2]
            a = []
            for q in cutlass.range_constexpr(4):
                h0 = (cw[q] & qkv_gate_m008_U32(0x87878787)) + base4
                h1 = (qkv_gate_m008_rotl4(cw[q]) & qkv_gate_m008_U32(0x87878787)) + base4
                a += [qkv_gate_m008_prmt(lw[2 * q], h0, 0x5140), qkv_gate_m008_prmt(lw[2 * q], h0, 0x7362),
                      qkv_gate_m008_prmt(lw[2 * q + 1], h1, 0x5140), qkv_gate_m008_prmt(lw[2 * q + 1], h1, 0x7362)]
            if cutlass.const_expr(not self.xa):
                load_x(s)
            if cutlass.const_expr(s + self.st < self.ku):
                if cutlass.const_expr(self.xa):
                    load_x(s + self.st)
                load_w(s + self.st)
                if cutlass.const_expr(self.cut):
                    qkv_gate_m008_cut(base4)
                if cutlass.const_expr(self.pf > 0):
                    if tid == 0:
                        if cutlass.const_expr(s + self.st + self.pf < self.ku):
                            qkv_gate_m008_prefetch(wb.iterator.toint() + cutlass.Int64(cta * (self.nw * 1536))
                                         + (s + self.st + self.pf) * ustep, self.nw * 1536)
            a, ep, nxt = qkv_gate_m008_patch(a, ep, nxt, my_e, s)
            xs = X[s]
            for n in cutlass.range_constexpr(self.mt):
                b = xs[2 * n] + xs[2 * n + 1]
                c = acc[4 * n:4 * n + 4]
                for q in cutlass.range_constexpr(4):
                    c = qkv_gate_m008_mma(c, a[4 * q:4 * q + 4], b[2 * q], b[2 * q + 1])
                acc[4 * n:4 * n + 4] = c
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=16)
        sb = qkv_gate_m008_U32(sm.toint())
        for n in cutlass.range_constexpr(self.mt):
            qkv_gate_m008_sts4(sb + qkv_gate_m008_U32((wki * self.ni + (wri * self.mt + n) * 32 + lane) * 16), acc[4 * n:4 * n + 4])
        cute.arch.sync_threads()
        for i0 in cutlass.range_constexpr(0, self.ni * 4, self.nt):
            i = tid + i0
            if i < self.ni * 4:
                v = qkv_gate_m008_lds(sb + qkv_gate_m008_U32(i * 4))
                for p in cutlass.range_constexpr(1, self.wk):
                    v = v + qkv_gate_m008_lds(sb + qkv_gate_m008_U32((p * self.ni * 4 + i) * 4))
                e_slot, e_c = i >> 2, i & 3
                e_ln, e_rest = e_slot & 31, e_slot >> 5
                e_n, e_wr = e_rest % self.mt, e_rest // self.mt
                row = (cta * self.wr + e_wr) * 16 + (e_ln >> 2) + 8 * (e_c >> 1)
                tok = e_n * 8 + 2 * (e_ln & 3) + (e_c & 1)
                qkv_gate_m008_stg(y.iterator.toint() + cutlass.Int64((tok * self.n + row) * 2), v)


def qkv_gate_m008_pack(w, cfg):
    op = qkv_gate_m008_Gemv(cfg)
    n, k = op.n, op.k
    assert tuple(w.shape) == (n, k)
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)
    hi7 = (v >> 8) & 127
    hist = torch.bincount(hi7.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = hi7 - base
    inwin = (d >= 0) & (d < 8)
    f = (torch.where(inwin, d, torch.zeros_like(d)) | (((v >> 15) & 1) << 7)).long().view(n // 16, k // 64, 32, 4, 2, 4)
    sh = torch.arange(4, device=w.device).long() * 8
    lo4, hi4 = (f[..., 0, :] << sh).sum(-1), (f[..., 1, :] << sh).sum(-1)
    code = (lo4 | (((hi4 >> 4) | (hi4 << 28)) & 0xFFFFFFFF)).to(torch.int64)
    code = torch.where(code >= 2 ** 31, code - 2 ** 32, code).to(torch.int32).contiguous().view(torch.uint8)
    lo = (v & 255).to(torch.uint8)
    units = torch.stack([lo[..., :16], lo[..., 16:], code.view(n // 16, k // 64, 32, 16)], dim=2).reshape(n // 16, k // 64, 1536)
    s_i = torch.arange(op.ku, device=w.device).view(op.ku, 1)
    gw = torch.arange(op.g, device=w.device).view(1, op.g)
    cta, warp = gw // op.nw, gw % op.nw
    rt = cta * op.wr + warp % op.wr
    ch = (warp // op.wr) * op.ku + s_i
    stream = units[rt.expand(op.ku, op.g).reshape(-1), ch.reshape(-1)].contiguous().view(-1)
    esc = torch.full((op.g, qkv_gate_m008_CAP), -1, dtype=torch.int64, device=w.device)
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    if er.numel():
        e_gw = (er // op.wr) * op.nw + (ec // op.ku) * op.wr + er % op.wr
        e_s = ec % op.ku
        order = torch.argsort(e_gw * 64 + e_s)
        e_gw, e_s, el, ev, x7 = e_gw[order], e_s[order], el[order], ev[order], (hi7[er, ec, el, ev] ^ base)[order]
        cnt = torch.bincount(e_gw, minlength=op.g)
        if int(cnt.max()) > qkv_gate_m008_CAP:
            return None
        rank = torch.arange(e_gw.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[e_gw]
        esc[e_gw, rank] = e_s << 26 | el << 21 | (ev >> 1) << 17 | (ev & 1) << 16 | x7
    esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).to(torch.int32).view(-1).contiguous()
    return stream, esc, base * 0x01010101


def qkv_gate_m008_compile(op):
    return cute.compile(op, gc_fake(cutlass.Uint8, (op.n * op.k * 3 // 2,)), gc_fake(cutlass.BFloat16, (op.mt * 8, op.k)),
                        gc_fake(cutlass.BFloat16, (op.mt * 8, op.n)), gc_fake(cutlass.Int32, (op.g * qkv_gate_m008_CAP,)),
                        cutlass.Uint32(0), cuda.CUstream(0), options=qkv_gate_m008_OPTS)


def qkv_gate_m008_build(weight, m, cfg, cls=None):
    op = (cls or qkv_gate_m008_Gemv)(cfg)
    if m != op.mt * 8 or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (op.n, op.k):
        return None
    packed = qkv_gate_m008_pack(weight, cfg)
    if packed is None:
        return None
    stream, esc, base4 = packed
    fn = qkv_gate_m008_compile(op)
    cs, ce, b4 = from_dlpack(stream, assumed_align=16), from_dlpack(esc, assumed_align=16), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((m, op.n), dtype=torch.bfloat16, device=x.device)
        fn(cs, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), ce, b4,
           cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner.held = (stream, esc)
    return runner

qkv_gate_m008_CFG = (1, 1, 16, 1, 2, 0, 0, 0, 0)


def qkv_gate_m008_entry(weight, m=None, n=None, k=None):
    if (m, n, k) != (8, qkv_gate_m008_N, qkv_gate_m008_K):
        return None
    return qkv_gate_m008_build(weight, 8, qkv_gate_m008_CFG)





o_m016_N, o_m016_K = 8192, 1024
o_m016_CAP = 32
o_m016_OPTS = "--ptxas-options=--register-usage-level=8"
o_m016_U32, o_m016_F32 = cutlass.Uint32, cutlass.Float32


def o_m016_iasm(ret, code, cons, *vals, loc=None, ip=None):
    return gc_llvm.inline_asm(ret, [v.ir_value(loc=loc, ip=ip) for v in vals], code, cons, loc=loc, ip=ip)


def o_m016_struct(n, t='i32'):
    return gc_ir.Type.parse('!llvm.struct<(' + ','.join([t] * n) + ')>')


def o_m016_unpack(st, n, typ, loc=None, ip=None):
    return [typ(gc_llvm.extractvalue(typ.mlir_type, st, [i], loc=loc, ip=ip)) for i in range(n)]


@gc_op
def o_m016_ldw(addr, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m016_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                            'ld.global.nc.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l',
                            has_side_effects=True, loc=loc, ip=ip)
    return o_m016_unpack(st, 4, o_m016_U32, loc, ip)


@gc_op
def o_m016_ldx(addr, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m016_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                            'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', has_side_effects=True,
                            loc=loc, ip=ip)
    return o_m016_unpack(st, 4, o_m016_U32, loc, ip)


@gc_op
def o_m016_ldxp(addr, ok, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m016_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), o_m016_U32(ok).ir_value(loc=loc, ip=ip)],
                            '{ .reg .pred p; setp.ne.u32 p, $5, 0; mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; '
                            'mov.u32 $3, 0; @p ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4]; }', '=r,=r,=r,=r,l,r',
                            has_side_effects=True, loc=loc, ip=ip)
    return o_m016_unpack(st, 4, o_m016_U32, loc, ip)


@gc_op
def o_m016_ld1(addr, *, loc=None, ip=None):
    return o_m016_U32(gc_llvm.inline_asm(o_m016_U32.mlir_type, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                                      'ld.global.nc.u32 $0, [$1];', '=r,l', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def o_m016_cut(key, *, loc=None, ip=None):
    gc_asm('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; '
           'trap; Z${:uid}: }', 'r,~{memory}', o_m016_U32(key), loc=loc, ip=ip)


@gc_op
def o_m016_rotl4(a, *, loc=None, ip=None):
    return o_m016_U32(o_m016_iasm(o_m016_U32.mlir_type, 'shf.l.wrap.b32 $0, $1, $1, 4;', '=r,r', a, loc=loc, ip=ip))


@gc_op
def o_m016_prmt(a, b, sel, *, loc=None, ip=None):
    return o_m016_U32(o_m016_iasm(o_m016_U32.mlir_type, f'prmt.b32 $0, $1, $2, {sel};', '=r,r,r', a, b, loc=loc, ip=ip))


@gc_op
def o_m016_mma(c, a, b0, b1, *, loc=None, ip=None):
    st = o_m016_iasm(o_m016_struct(4, 'f32'), 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, '
                  '{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};', '=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3', *a, b0, b1, *c,
                  loc=loc, ip=ip)
    return o_m016_unpack(st, 4, o_m016_F32, loc, ip)


@gc_op
def o_m016_sts4(addr, v, *, loc=None, ip=None):
    gc_asm('st.shared.v4.f32 [$0], {$1,$2,$3,$4};', 'r,f,f,f,f,~{memory}', o_m016_U32(addr), *v, loc=loc, ip=ip)


@gc_op
def o_m016_lds(addr, *, loc=None, ip=None):
    return o_m016_F32(gc_llvm.inline_asm(o_m016_F32.mlir_type, [o_m016_U32(addr).ir_value(loc=loc, ip=ip)], 'ld.shared.f32 $0, [$1];',
                                      '=f,r', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def o_m016_stg(addr, v, *, loc=None, ip=None):
    gc_asm('{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }', 'l,f,~{memory}', cutlass.Int64(addr), v,
           loc=loc, ip=ip)


def o_m016_patch_asm(u):
    s = ['{', '.reg .pred p, h;', '.reg .b32 t, rg, xr, me;', 'mov.b32 me, $18;', 'L${:uid}:', 'shr.u32 t, $17, 26;',
         f'setp.ne.u32 p, t, {u};', '@p bra D${:uid};', 'bfe.u32 t, $17, 21, 5;', 'mov.u32 rg, %laneid;',
         'setp.eq.u32 p, t, rg;', 'bfe.u32 rg, $17, 17, 4;', 'and.b32 xr, $17, 127;', 'shl.b32 xr, xr, 8;',
         'and.b32 t, $17, 65536;', 'setp.ne.u32 h, t, 0;', '@h shl.b32 xr, xr, 16;', 'selp.b32 xr, xr, 0, p;']
    for r in range(16):
        s += [f'setp.eq.u32 p, rg, {r};', f'@p xor.b32 ${r}, ${r}, xr;']
    s += ['add.u32 $16, $16, 1;', 'setp.lt.u32 p, $16, 32;', 'shfl.sync.idx.b32 $17, me, $16, 31, -1;',
          '@!p mov.b32 $17, -1;', 'bra L${:uid};', 'D${:uid}:', '}']
    return '\n'.join(s)


@gc_op
def o_m016_patch(a, ep, nxt, my_e, u, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m016_struct(18), [v.ir_value(loc=loc, ip=ip) for v in (my_e, *a, ep, nxt)],
                            o_m016_patch_asm(u), ','.join(['=r'] * 18 + ['r'] + [str(i) for i in range(18)]),
                            has_side_effects=True, loc=loc, ip=ip)
    v = o_m016_unpack(st, 18, o_m016_U32, loc, ip)
    return v[:16], v[16], v[17]


class o_m016_Gemv:

    def __init__(self, cfg):
        self.mt, self.rt, self.wr, self.wk, self.st, self.minb, self.cut, self.ntok, self.n, self.k, self.dq = cfg
        self.nw = self.wr * self.wk
        self.nt = 32 * self.nw
        self.ku = self.k // (64 * self.wk)
        self.vr = self.wr * self.rt
        self.ctas = self.n // (16 * self.vr)
        assert self.n % (16 * self.vr) == 0 and self.k % (64 * self.wk) == 0
        assert self.ku * self.rt < 63
        assert 8 * (self.mt - 1) < self.ntok <= 8 * self.mt
        self.g = self.ctas * self.nw
        self.ws = self.rt * 1536
        self.ni = self.vr * self.mt * 32
        self.smem = self.wk * self.ni * 16
        self.xs = self.mt
        self.mq = self.mt

    def xfrag(self, xbase, n, s, lane):
        a = xbase + (n * 8 * self.k + s * 64) * 2
        if cutlass.const_expr(self.ntok < 8 * self.mt and n == self.mt - 1):
            ok = o_m016_U32((lane >> 2) < self.ntok - 8 * n)
            return o_m016_ldxp(a, ok) + o_m016_ldxp(a + 16, ok)
        return o_m016_ldx(a) + o_m016_ldx(a + 16)

    @cute.jit
    def __call__(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32,
                 stream: cuda.CUstream):
        bounds = {'min_blocks_per_mp': self.minb} if self.minb else {}
        self.kernel(wb, x, y, esc, base4).launch(grid=(self.ctas, 1, 1), block=(self.nt, 1, 1),
                                                 max_number_threads=(self.nt, 1, 1), smem=self.smem, stream=stream,
                                                 **bounds)

    @cute.kernel
    def kernel(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        wri = warp % self.wr
        wki = warp // self.wr
        gw = cta * self.nw + warp
        ustep = self.g * self.ws
        wbase = wb.iterator.toint() + cutlass.Int64(gw * self.ws + lane * 16)
        xrow = lane >> 2
        if cutlass.const_expr(self.ntok < 8):
            xrow = (lane >> 2) % self.ntok
        xbase = x.iterator.toint() + cutlass.Int64((xrow * self.k + wki * (self.ku * 64) + (lane & 3) * 16) * 2)
        my_e = o_m016_ld1(esc.iterator.toint() + cutlass.Int64((gw * 32 + lane) * 4))
        W, X = {}, {}

        def load_unit(s, r):
            return [o_m016_ldw(wbase + s * ustep + r * 1536 + l * 512) for l in range(3)]

        def load_w(s):
            W[s] = [load_unit(s, r) for r in range(self.rt)]

        def decode(u):
            lw, cw = u[0] + u[1], u[2]
            a = []
            for q in cutlass.range_constexpr(4):
                h0 = (cw[q] & o_m016_U32(0x87878787)) + base4
                h1 = (o_m016_rotl4(cw[q]) & o_m016_U32(0x87878787)) + base4
                a += [o_m016_prmt(lw[2 * q], h0, 0x5140), o_m016_prmt(lw[2 * q], h0, 0x7362),
                      o_m016_prmt(lw[2 * q + 1], h1, 0x5140), o_m016_prmt(lw[2 * q + 1], h1, 0x7362)]
            return a

        def mmas(r, a, xs):
            for n in cutlass.range_constexpr(self.mq):
                b = xs[n % self.xs]
                o = 4 * (r * self.mt + n)
                c = acc[o:o + 4]
                for q in cutlass.range_constexpr(4):
                    c = o_m016_mma(c, a[4 * q:4 * q + 4], b[2 * q], b[2 * q + 1])
                acc[o:o + 4] = c

        for s in cutlass.range_constexpr(self.st):
            load_w(s)
            if cutlass.const_expr(self.cut & 1):
                o_m016_cut(base4)
        acc = [o_m016_F32(0.0)] * (4 * self.mt * self.rt)
        ep = o_m016_U32(0)
        nxt = o_m016_U32(cute.arch.shuffle_sync(my_e, 0))
        for s in cutlass.range_constexpr(self.ku):
            if cutlass.const_expr(self.dq == 0):
                A = [decode(W[s][r]) for r in range(self.rt)]
                X[s] = [self.xfrag(xbase, n, s, lane) for n in range(self.xs)]
                if cutlass.const_expr(s + self.st < self.ku):
                    load_w(s + self.st)
                    if cutlass.const_expr(self.cut & 1):
                        o_m016_cut(base4)
                for r in cutlass.range_constexpr(self.rt):
                    A[r], ep, nxt = o_m016_patch(A[r], ep, nxt, my_e, s * self.rt + r)
                for r in cutlass.range_constexpr(self.rt):
                    mmas(r, A[r], X[s])
            else:
                if cutlass.const_expr(self.cut & 2):
                    o_m016_cut(base4)
                X[s] = [self.xfrag(xbase, n, s, lane) for n in range(self.xs)]
                for r in cutlass.range_constexpr(self.rt):
                    a = decode(W[s][r])
                    if cutlass.const_expr(self.dq == 2 and s + self.st < self.ku):
                        W.setdefault(s + self.st, [None] * self.rt)[r] = load_unit(s + self.st, r)
                        if cutlass.const_expr(self.cut & 1):
                            o_m016_cut(base4)
                    a, ep, nxt = o_m016_patch(a, ep, nxt, my_e, s * self.rt + r)
                    mmas(r, a, X[s])
                    if cutlass.const_expr(self.dq == 1 and s + self.st < self.ku):
                        W.setdefault(s + self.st, [None] * self.rt)[r] = load_unit(s + self.st, r)
                        if cutlass.const_expr(self.cut & 1):
                            o_m016_cut(base4)
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=16)
        sb = o_m016_U32(sm.toint())
        for r in cutlass.range_constexpr(self.rt):
            for n in cutlass.range_constexpr(self.mt):
                o = 4 * (r * self.mt + n)
                o_m016_sts4(sb + o_m016_U32((wki * self.ni + ((wri * self.rt + r) * self.mt + n) * 32 + lane) * 16), acc[o:o + 4])
        cute.arch.sync_threads()
        for i0 in cutlass.range_constexpr(0, self.ni * 4, self.nt):
            i = tid + i0
            if i < self.ni * 4:
                e_slot, e_c = i >> 2, i & 3
                e_ln, e_rest = e_slot & 31, e_slot >> 5
                e_n, e_vr = e_rest % self.mt, e_rest // self.mt
                tok = e_n * 8 + 2 * (e_ln & 3) + (e_c & 1)
                if tok < self.ntok:
                    v = o_m016_lds(sb + o_m016_U32(i * 4))
                    for p in cutlass.range_constexpr(1, self.wk):
                        v = v + o_m016_lds(sb + o_m016_U32((p * self.ni * 4 + i) * 4))
                    row = (cta * self.vr + e_vr) * 16 + (e_ln >> 2) + 8 * (e_c >> 1)
                    o_m016_stg(y.iterator.toint() + cutlass.Int64((tok * self.n + row) * 2), v)


def o_m016_pack(w, cfg):
    op = o_m016_Gemv(cfg)
    n, k = op.n, op.k
    assert tuple(w.shape) == (n, k)
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)
    hi7 = (v >> 8) & 127
    hist = torch.bincount(hi7.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = hi7 - base
    inwin = (d >= 0) & (d < 8)
    f = (torch.where(inwin, d, torch.zeros_like(d)) | (((v >> 15) & 1) << 7)).long().view(n // 16, k // 64, 32, 4, 2, 4)
    sh = torch.arange(4, device=w.device).long() * 8
    lo4, hi4 = (f[..., 0, :] << sh).sum(-1), (f[..., 1, :] << sh).sum(-1)
    code = (lo4 | (((hi4 >> 4) | (hi4 << 28)) & 0xFFFFFFFF)).to(torch.int64)
    code = torch.where(code >= 2 ** 31, code - 2 ** 32, code).to(torch.int32).contiguous().view(torch.uint8)
    lo = (v & 255).to(torch.uint8)
    units = torch.stack([lo[..., :16], lo[..., 16:], code.view(n // 16, k // 64, 32, 16)], dim=2).reshape(n // 16, k // 64, 1536)
    s_i = torch.arange(op.ku, device=w.device).view(op.ku, 1, 1)
    gw = torch.arange(op.g, device=w.device).view(1, op.g, 1)
    r_i = torch.arange(op.rt, device=w.device).view(1, 1, op.rt)
    cta, warp = gw // op.nw, gw % op.nw
    rtile = (cta * op.wr + warp % op.wr) * op.rt + r_i
    ch = (warp // op.wr) * op.ku + s_i
    shp = (op.ku, op.g, op.rt)
    stream = units[rtile.expand(shp).reshape(-1), ch.expand(shp).reshape(-1)].contiguous().view(-1)
    esc = torch.full((op.g, o_m016_CAP), -1, dtype=torch.int64, device=w.device)
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    if er.numel():
        e_gw = (er // op.vr) * op.nw + (ec // op.ku) * op.wr + (er % op.vr) // op.rt
        e_s = (ec % op.ku) * op.rt + er % op.rt
        order = torch.argsort(e_gw * 64 + e_s)
        e_gw, e_s, el, ev, x7 = e_gw[order], e_s[order], el[order], ev[order], (hi7[er, ec, el, ev] ^ base)[order]
        cnt = torch.bincount(e_gw, minlength=op.g)
        if int(cnt.max()) > o_m016_CAP:
            return None
        rank = torch.arange(e_gw.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[e_gw]
        esc[e_gw, rank] = e_s << 26 | el << 21 | (ev >> 1) << 17 | (ev & 1) << 16 | x7
    esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).to(torch.int32).view(-1).contiguous()
    return stream, esc, base * 0x01010101


def o_m016_compile(op):
    return cute.compile(op, gc_fake(cutlass.Uint8, (op.n * op.k * 3 // 2,)), gc_fake(cutlass.BFloat16, (op.ntok, op.k)),
                        gc_fake(cutlass.BFloat16, (op.ntok, op.n)), gc_fake(cutlass.Int32, (op.g * o_m016_CAP,)),
                        cutlass.Uint32(0), cuda.CUstream(0), options=o_m016_OPTS)


def o_m016_build(weight, m, cfg, cls=None):
    op = (cls or o_m016_Gemv)(cfg)
    if m != op.ntok or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (op.n, op.k):
        return None
    packed = o_m016_pack(weight, cfg)
    if packed is None:
        return None
    stream, esc, base4 = packed
    fn = o_m016_compile(op)
    cs, ce, b4 = from_dlpack(stream, assumed_align=16), from_dlpack(esc, assumed_align=16), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((m, op.n), dtype=torch.bfloat16, device=x.device)
        fn(cs, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), ce, b4,
           cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner.held = (stream, esc)
    return runner

o_m016_CFG = (2, 1, 1, 8, 1, 4, 0, 16, 8192, 1024, 1)


def o_m016_entry(weight, m=None, n=None, k=None):
    if (m, n, k) != (16, o_m016_N, o_m016_K):
        return None
    return o_m016_build(weight[:o_m016_N], 16, o_m016_CFG)





o_m001_N, o_m001_K = 8192, 1024
o_m001_CAP = 32
o_m001_OPTS = "--ptxas-options=--register-usage-level=8"
o_m001_U32, o_m001_F32 = cutlass.Uint32, cutlass.Float32


def o_m001_iasm(ret, code, cons, *vals, loc=None, ip=None):
    return gc_llvm.inline_asm(ret, [v.ir_value(loc=loc, ip=ip) for v in vals], code, cons, loc=loc, ip=ip)


def o_m001_struct(n, t='i32'):
    return gc_ir.Type.parse('!llvm.struct<(' + ','.join([t] * n) + ')>')


def o_m001_unpack(st, n, typ, loc=None, ip=None):
    return [typ(gc_llvm.extractvalue(typ.mlir_type, st, [i], loc=loc, ip=ip)) for i in range(n)]


@gc_op
def o_m001_ldw(addr, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m001_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                            'ld.global.nc.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l',
                            has_side_effects=True, loc=loc, ip=ip)
    return o_m001_unpack(st, 4, o_m001_U32, loc, ip)


@gc_op
def o_m001_ldx(addr, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m001_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                            'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', has_side_effects=True,
                            loc=loc, ip=ip)
    return o_m001_unpack(st, 4, o_m001_U32, loc, ip)


@gc_op
def o_m001_ldxp(addr, ok, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m001_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), o_m001_U32(ok).ir_value(loc=loc, ip=ip)],
                            '{ .reg .pred p; setp.ne.u32 p, $5, 0; mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; '
                            'mov.u32 $3, 0; @p ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4]; }', '=r,=r,=r,=r,l,r',
                            has_side_effects=True, loc=loc, ip=ip)
    return o_m001_unpack(st, 4, o_m001_U32, loc, ip)


@gc_op
def o_m001_ld1(addr, *, loc=None, ip=None):
    return o_m001_U32(gc_llvm.inline_asm(o_m001_U32.mlir_type, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                                      'ld.global.nc.u32 $0, [$1];', '=r,l', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def o_m001_cut(key, *, loc=None, ip=None):
    gc_asm('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; '
           'trap; Z${:uid}: }', 'r,~{memory}', o_m001_U32(key), loc=loc, ip=ip)


@gc_op
def o_m001_rotl4(a, *, loc=None, ip=None):
    return o_m001_U32(o_m001_iasm(o_m001_U32.mlir_type, 'shf.l.wrap.b32 $0, $1, $1, 4;', '=r,r', a, loc=loc, ip=ip))


@gc_op
def o_m001_prmt(a, b, sel, *, loc=None, ip=None):
    return o_m001_U32(o_m001_iasm(o_m001_U32.mlir_type, f'prmt.b32 $0, $1, $2, {sel};', '=r,r,r', a, b, loc=loc, ip=ip))


@gc_op
def o_m001_mma(c, a, b0, b1, *, loc=None, ip=None):
    st = o_m001_iasm(o_m001_struct(4, 'f32'), 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, '
                  '{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};', '=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3', *a, b0, b1, *c,
                  loc=loc, ip=ip)
    return o_m001_unpack(st, 4, o_m001_F32, loc, ip)


@gc_op
def o_m001_sts4(addr, v, *, loc=None, ip=None):
    gc_asm('st.shared.v4.f32 [$0], {$1,$2,$3,$4};', 'r,f,f,f,f,~{memory}', o_m001_U32(addr), *v, loc=loc, ip=ip)


@gc_op
def o_m001_lds(addr, *, loc=None, ip=None):
    return o_m001_F32(gc_llvm.inline_asm(o_m001_F32.mlir_type, [o_m001_U32(addr).ir_value(loc=loc, ip=ip)], 'ld.shared.f32 $0, [$1];',
                                      '=f,r', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def o_m001_stg(addr, v, *, loc=None, ip=None):
    gc_asm('{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }', 'l,f,~{memory}', cutlass.Int64(addr), v,
           loc=loc, ip=ip)


def o_m001_patch_asm(u):
    s = ['{', '.reg .pred p, h;', '.reg .b32 t, rg, xr, me;', 'mov.b32 me, $18;', 'L${:uid}:', 'shr.u32 t, $17, 26;',
         f'setp.ne.u32 p, t, {u};', '@p bra D${:uid};', 'bfe.u32 t, $17, 21, 5;', 'mov.u32 rg, %laneid;',
         'setp.eq.u32 p, t, rg;', 'bfe.u32 rg, $17, 17, 4;', 'and.b32 xr, $17, 127;', 'shl.b32 xr, xr, 8;',
         'and.b32 t, $17, 65536;', 'setp.ne.u32 h, t, 0;', '@h shl.b32 xr, xr, 16;', 'selp.b32 xr, xr, 0, p;']
    for r in range(16):
        s += [f'setp.eq.u32 p, rg, {r};', f'@p xor.b32 ${r}, ${r}, xr;']
    s += ['add.u32 $16, $16, 1;', 'setp.lt.u32 p, $16, 32;', 'shfl.sync.idx.b32 $17, me, $16, 31, -1;',
          '@!p mov.b32 $17, -1;', 'bra L${:uid};', 'D${:uid}:', '}']
    return '\n'.join(s)


@gc_op
def o_m001_patch(a, ep, nxt, my_e, u, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m001_struct(18), [v.ir_value(loc=loc, ip=ip) for v in (my_e, *a, ep, nxt)],
                            o_m001_patch_asm(u), ','.join(['=r'] * 18 + ['r'] + [str(i) for i in range(18)]),
                            has_side_effects=True, loc=loc, ip=ip)
    v = o_m001_unpack(st, 18, o_m001_U32, loc, ip)
    return v[:16], v[16], v[17]


class o_m001_Gemv:

    def __init__(self, cfg):
        self.mt, self.rt, self.wr, self.wk, self.st, self.minb, self.cut, self.ntok, self.n, self.k, self.dq = cfg
        self.nw = self.wr * self.wk
        self.nt = 32 * self.nw
        self.ku = self.k // (64 * self.wk)
        self.vr = self.wr * self.rt
        self.ctas = self.n // (16 * self.vr)
        assert self.n % (16 * self.vr) == 0 and self.k % (64 * self.wk) == 0
        assert self.ku * self.rt < 63
        assert 8 * (self.mt - 1) < self.ntok <= 8 * self.mt
        self.g = self.ctas * self.nw
        self.ws = self.rt * 1536
        self.ni = self.vr * self.mt * 32
        self.smem = self.wk * self.ni * 16
        self.xs = self.mt
        self.mq = self.mt

    def xfrag(self, xbase, n, s, lane):
        a = xbase + (n * 8 * self.k + s * 64) * 2
        if cutlass.const_expr(self.ntok < 8 * self.mt and n == self.mt - 1):
            ok = o_m001_U32((lane >> 2) < self.ntok - 8 * n)
            return o_m001_ldxp(a, ok) + o_m001_ldxp(a + 16, ok)
        return o_m001_ldx(a) + o_m001_ldx(a + 16)

    @cute.jit
    def __call__(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32,
                 stream: cuda.CUstream):
        bounds = {'min_blocks_per_mp': self.minb} if self.minb else {}
        self.kernel(wb, x, y, esc, base4).launch(grid=(self.ctas, 1, 1), block=(self.nt, 1, 1),
                                                 max_number_threads=(self.nt, 1, 1), smem=self.smem, stream=stream,
                                                 **bounds)

    @cute.kernel
    def kernel(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        wri = warp % self.wr
        wki = warp // self.wr
        gw = cta * self.nw + warp
        ustep = self.g * self.ws
        wbase = wb.iterator.toint() + cutlass.Int64(gw * self.ws + lane * 16)
        xrow = lane >> 2
        if cutlass.const_expr(self.ntok < 8):
            xrow = (lane >> 2) % self.ntok
        xbase = x.iterator.toint() + cutlass.Int64((xrow * self.k + wki * (self.ku * 64) + (lane & 3) * 16) * 2)
        my_e = o_m001_ld1(esc.iterator.toint() + cutlass.Int64((gw * 32 + lane) * 4))
        W, X = {}, {}

        def load_unit(s, r):
            return [o_m001_ldw(wbase + s * ustep + r * 1536 + l * 512) for l in range(3)]

        def load_w(s):
            W[s] = [load_unit(s, r) for r in range(self.rt)]

        def decode(u):
            lw, cw = u[0] + u[1], u[2]
            a = []
            for q in cutlass.range_constexpr(4):
                h0 = (cw[q] & o_m001_U32(0x87878787)) + base4
                h1 = (o_m001_rotl4(cw[q]) & o_m001_U32(0x87878787)) + base4
                a += [o_m001_prmt(lw[2 * q], h0, 0x5140), o_m001_prmt(lw[2 * q], h0, 0x7362),
                      o_m001_prmt(lw[2 * q + 1], h1, 0x5140), o_m001_prmt(lw[2 * q + 1], h1, 0x7362)]
            return a

        def mmas(r, a, xs):
            for n in cutlass.range_constexpr(self.mq):
                b = xs[n % self.xs]
                o = 4 * (r * self.mt + n)
                c = acc[o:o + 4]
                for q in cutlass.range_constexpr(4):
                    c = o_m001_mma(c, a[4 * q:4 * q + 4], b[2 * q], b[2 * q + 1])
                acc[o:o + 4] = c

        for s in cutlass.range_constexpr(self.st):
            load_w(s)
            if cutlass.const_expr(self.cut & 1):
                o_m001_cut(base4)
        acc = [o_m001_F32(0.0)] * (4 * self.mt * self.rt)
        ep = o_m001_U32(0)
        nxt = o_m001_U32(cute.arch.shuffle_sync(my_e, 0))
        for s in cutlass.range_constexpr(self.ku):
            if cutlass.const_expr(self.dq == 0):
                A = [decode(W[s][r]) for r in range(self.rt)]
                X[s] = [self.xfrag(xbase, n, s, lane) for n in range(self.xs)]
                if cutlass.const_expr(s + self.st < self.ku):
                    load_w(s + self.st)
                    if cutlass.const_expr(self.cut & 1):
                        o_m001_cut(base4)
                for r in cutlass.range_constexpr(self.rt):
                    A[r], ep, nxt = o_m001_patch(A[r], ep, nxt, my_e, s * self.rt + r)
                for r in cutlass.range_constexpr(self.rt):
                    mmas(r, A[r], X[s])
            else:
                if cutlass.const_expr(self.cut & 2):
                    o_m001_cut(base4)
                X[s] = [self.xfrag(xbase, n, s, lane) for n in range(self.xs)]
                for r in cutlass.range_constexpr(self.rt):
                    a = decode(W[s][r])
                    if cutlass.const_expr(self.dq == 2 and s + self.st < self.ku):
                        W.setdefault(s + self.st, [None] * self.rt)[r] = load_unit(s + self.st, r)
                        if cutlass.const_expr(self.cut & 1):
                            o_m001_cut(base4)
                    a, ep, nxt = o_m001_patch(a, ep, nxt, my_e, s * self.rt + r)
                    mmas(r, a, X[s])
                    if cutlass.const_expr(self.dq == 1 and s + self.st < self.ku):
                        W.setdefault(s + self.st, [None] * self.rt)[r] = load_unit(s + self.st, r)
                        if cutlass.const_expr(self.cut & 1):
                            o_m001_cut(base4)
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=16)
        sb = o_m001_U32(sm.toint())
        for r in cutlass.range_constexpr(self.rt):
            for n in cutlass.range_constexpr(self.mt):
                o = 4 * (r * self.mt + n)
                o_m001_sts4(sb + o_m001_U32((wki * self.ni + ((wri * self.rt + r) * self.mt + n) * 32 + lane) * 16), acc[o:o + 4])
        cute.arch.sync_threads()
        for i0 in cutlass.range_constexpr(0, self.ni * 4, self.nt):
            i = tid + i0
            if i < self.ni * 4:
                e_slot, e_c = i >> 2, i & 3
                e_ln, e_rest = e_slot & 31, e_slot >> 5
                e_n, e_vr = e_rest % self.mt, e_rest // self.mt
                tok = e_n * 8 + 2 * (e_ln & 3) + (e_c & 1)
                if tok < self.ntok:
                    v = o_m001_lds(sb + o_m001_U32(i * 4))
                    for p in cutlass.range_constexpr(1, self.wk):
                        v = v + o_m001_lds(sb + o_m001_U32((p * self.ni * 4 + i) * 4))
                    row = (cta * self.vr + e_vr) * 16 + (e_ln >> 2) + 8 * (e_c >> 1)
                    o_m001_stg(y.iterator.toint() + cutlass.Int64((tok * self.n + row) * 2), v)


def o_m001_pack(w, cfg):
    op = o_m001_Gemv(cfg)
    n, k = op.n, op.k
    assert tuple(w.shape) == (n, k)
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)
    hi7 = (v >> 8) & 127
    hist = torch.bincount(hi7.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = hi7 - base
    inwin = (d >= 0) & (d < 8)
    f = (torch.where(inwin, d, torch.zeros_like(d)) | (((v >> 15) & 1) << 7)).long().view(n // 16, k // 64, 32, 4, 2, 4)
    sh = torch.arange(4, device=w.device).long() * 8
    lo4, hi4 = (f[..., 0, :] << sh).sum(-1), (f[..., 1, :] << sh).sum(-1)
    code = (lo4 | (((hi4 >> 4) | (hi4 << 28)) & 0xFFFFFFFF)).to(torch.int64)
    code = torch.where(code >= 2 ** 31, code - 2 ** 32, code).to(torch.int32).contiguous().view(torch.uint8)
    lo = (v & 255).to(torch.uint8)
    units = torch.stack([lo[..., :16], lo[..., 16:], code.view(n // 16, k // 64, 32, 16)], dim=2).reshape(n // 16, k // 64, 1536)
    s_i = torch.arange(op.ku, device=w.device).view(op.ku, 1, 1)
    gw = torch.arange(op.g, device=w.device).view(1, op.g, 1)
    r_i = torch.arange(op.rt, device=w.device).view(1, 1, op.rt)
    cta, warp = gw // op.nw, gw % op.nw
    rtile = (cta * op.wr + warp % op.wr) * op.rt + r_i
    ch = (warp // op.wr) * op.ku + s_i
    shp = (op.ku, op.g, op.rt)
    stream = units[rtile.expand(shp).reshape(-1), ch.expand(shp).reshape(-1)].contiguous().view(-1)
    esc = torch.full((op.g, o_m001_CAP), -1, dtype=torch.int64, device=w.device)
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    if er.numel():
        e_gw = (er // op.vr) * op.nw + (ec // op.ku) * op.wr + (er % op.vr) // op.rt
        e_s = (ec % op.ku) * op.rt + er % op.rt
        order = torch.argsort(e_gw * 64 + e_s)
        e_gw, e_s, el, ev, x7 = e_gw[order], e_s[order], el[order], ev[order], (hi7[er, ec, el, ev] ^ base)[order]
        cnt = torch.bincount(e_gw, minlength=op.g)
        if int(cnt.max()) > o_m001_CAP:
            return None
        rank = torch.arange(e_gw.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[e_gw]
        esc[e_gw, rank] = e_s << 26 | el << 21 | (ev >> 1) << 17 | (ev & 1) << 16 | x7
    esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).to(torch.int32).view(-1).contiguous()
    return stream, esc, base * 0x01010101


def o_m001_compile(op):
    return cute.compile(op, gc_fake(cutlass.Uint8, (op.n * op.k * 3 // 2,)), gc_fake(cutlass.BFloat16, (op.ntok, op.k)),
                        gc_fake(cutlass.BFloat16, (op.ntok, op.n)), gc_fake(cutlass.Int32, (op.g * o_m001_CAP,)),
                        cutlass.Uint32(0), cuda.CUstream(0), options=o_m001_OPTS)


def o_m001_build(weight, m, cfg, cls=None):
    op = (cls or o_m001_Gemv)(cfg)
    if m != op.ntok or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (op.n, op.k):
        return None
    packed = o_m001_pack(weight, cfg)
    if packed is None:
        return None
    stream, esc, base4 = packed
    fn = o_m001_compile(op)
    cs, ce, b4 = from_dlpack(stream, assumed_align=16), from_dlpack(esc, assumed_align=16), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((m, op.n), dtype=torch.bfloat16, device=x.device)
        fn(cs, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), ce, b4,
           cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner.held = (stream, esc)
    return runner

o_m001_CFG = (1, 1, 1, 8, 1, 4, 0, 1, 8192, 1024, 1)


def o_m001_entry(weight, m=None, n=None, k=None):
    if (m, n, k) != (1, o_m001_N, o_m001_K):
        return None
    return o_m001_build(weight[:o_m001_N], 1, o_m001_CFG)





pooler_m001_N, pooler_m001_K = 4096, 8192
pooler_m001_CAP = 32
pooler_m001_OPTS = "--ptxas-options=--register-usage-level=8"
pooler_m001_U32, pooler_m001_F32 = cutlass.Uint32, cutlass.Float32


def pooler_m001_iasm(ret, code, cons, *vals, loc=None, ip=None):
    return gc_llvm.inline_asm(ret, [v.ir_value(loc=loc, ip=ip) for v in vals], code, cons, loc=loc, ip=ip)


def pooler_m001_struct(n, t='i32'):
    return gc_ir.Type.parse('!llvm.struct<(' + ','.join([t] * n) + ')>')


def pooler_m001_unpack(st, n, typ, loc=None, ip=None):
    return [typ(gc_llvm.extractvalue(typ.mlir_type, st, [i], loc=loc, ip=ip)) for i in range(n)]


@gc_op
def pooler_m001_ldw(addr, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(pooler_m001_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                            'ld.global.nc.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l',
                            has_side_effects=True, loc=loc, ip=ip)
    return pooler_m001_unpack(st, 4, pooler_m001_U32, loc, ip)


@gc_op
def pooler_m001_ldx(addr, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(pooler_m001_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                            'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', has_side_effects=True,
                            loc=loc, ip=ip)
    return pooler_m001_unpack(st, 4, pooler_m001_U32, loc, ip)


@gc_op
def pooler_m001_ldxp(addr, ok, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(pooler_m001_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), pooler_m001_U32(ok).ir_value(loc=loc, ip=ip)],
                            '{ .reg .pred p; setp.ne.u32 p, $5, 0; mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; '
                            'mov.u32 $3, 0; @p ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4]; }', '=r,=r,=r,=r,l,r',
                            has_side_effects=True, loc=loc, ip=ip)
    return pooler_m001_unpack(st, 4, pooler_m001_U32, loc, ip)


@gc_op
def pooler_m001_ld1(addr, *, loc=None, ip=None):
    return pooler_m001_U32(gc_llvm.inline_asm(pooler_m001_U32.mlir_type, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                                      'ld.global.nc.u32 $0, [$1];', '=r,l', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def pooler_m001_cut(key, *, loc=None, ip=None):
    gc_asm('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; '
           'trap; Z${:uid}: }', 'r,~{memory}', pooler_m001_U32(key), loc=loc, ip=ip)


@gc_op
def pooler_m001_rotl4(a, *, loc=None, ip=None):
    return pooler_m001_U32(pooler_m001_iasm(pooler_m001_U32.mlir_type, 'shf.l.wrap.b32 $0, $1, $1, 4;', '=r,r', a, loc=loc, ip=ip))


@gc_op
def pooler_m001_prmt(a, b, sel, *, loc=None, ip=None):
    return pooler_m001_U32(pooler_m001_iasm(pooler_m001_U32.mlir_type, f'prmt.b32 $0, $1, $2, {sel};', '=r,r,r', a, b, loc=loc, ip=ip))


@gc_op
def pooler_m001_mma(c, a, b0, b1, *, loc=None, ip=None):
    st = pooler_m001_iasm(pooler_m001_struct(4, 'f32'), 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, '
                  '{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};', '=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3', *a, b0, b1, *c,
                  loc=loc, ip=ip)
    return pooler_m001_unpack(st, 4, pooler_m001_F32, loc, ip)


@gc_op
def pooler_m001_sts4(addr, v, *, loc=None, ip=None):
    gc_asm('st.shared.v4.f32 [$0], {$1,$2,$3,$4};', 'r,f,f,f,f,~{memory}', pooler_m001_U32(addr), *v, loc=loc, ip=ip)


@gc_op
def pooler_m001_lds(addr, *, loc=None, ip=None):
    return pooler_m001_F32(gc_llvm.inline_asm(pooler_m001_F32.mlir_type, [pooler_m001_U32(addr).ir_value(loc=loc, ip=ip)], 'ld.shared.f32 $0, [$1];',
                                      '=f,r', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def pooler_m001_stg(addr, v, *, loc=None, ip=None):
    gc_asm('{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }', 'l,f,~{memory}', cutlass.Int64(addr), v,
           loc=loc, ip=ip)


def pooler_m001_patch_asm(u):
    s = ['{', '.reg .pred p, h;', '.reg .b32 t, rg, xr, me;', 'mov.b32 me, $18;', 'L${:uid}:', 'shr.u32 t, $17, 26;',
         f'setp.ne.u32 p, t, {u};', '@p bra D${:uid};', 'bfe.u32 t, $17, 21, 5;', 'mov.u32 rg, %laneid;',
         'setp.eq.u32 p, t, rg;', 'bfe.u32 rg, $17, 17, 4;', 'and.b32 xr, $17, 127;', 'shl.b32 xr, xr, 8;',
         'and.b32 t, $17, 65536;', 'setp.ne.u32 h, t, 0;', '@h shl.b32 xr, xr, 16;', 'selp.b32 xr, xr, 0, p;']
    for r in range(16):
        s += [f'setp.eq.u32 p, rg, {r};', f'@p xor.b32 ${r}, ${r}, xr;']
    s += ['add.u32 $16, $16, 1;', 'setp.lt.u32 p, $16, 32;', 'shfl.sync.idx.b32 $17, me, $16, 31, -1;',
          '@!p mov.b32 $17, -1;', 'bra L${:uid};', 'D${:uid}:', '}']
    return '\n'.join(s)


@gc_op
def pooler_m001_patch(a, ep, nxt, my_e, u, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(pooler_m001_struct(18), [v.ir_value(loc=loc, ip=ip) for v in (my_e, *a, ep, nxt)],
                            pooler_m001_patch_asm(u), ','.join(['=r'] * 18 + ['r'] + [str(i) for i in range(18)]),
                            has_side_effects=True, loc=loc, ip=ip)
    v = pooler_m001_unpack(st, 18, pooler_m001_U32, loc, ip)
    return v[:16], v[16], v[17]


class pooler_m001_Gemv:

    def __init__(self, cfg):
        self.mt, self.rt, self.wr, self.wk, self.st, self.minb, self.cut, self.ntok, self.n, self.k, self.dq = cfg
        self.nw = self.wr * self.wk
        self.nt = 32 * self.nw
        self.ku = self.k // (64 * self.wk)
        self.vr = self.wr * self.rt
        self.ctas = self.n // (16 * self.vr)
        assert self.n % (16 * self.vr) == 0 and self.k % (64 * self.wk) == 0
        assert self.ku * self.rt < 63
        assert 8 * (self.mt - 1) < self.ntok <= 8 * self.mt
        self.g = self.ctas * self.nw
        self.ws = self.rt * 1536
        self.ni = self.vr * self.mt * 32
        self.smem = self.wk * self.ni * 16
        self.xs = self.mt
        self.mq = self.mt

    def xfrag(self, xbase, n, s, lane):
        a = xbase + (n * 8 * self.k + s * 64) * 2
        if cutlass.const_expr(self.ntok < 8 * self.mt and n == self.mt - 1):
            ok = pooler_m001_U32((lane >> 2) < self.ntok - 8 * n)
            return pooler_m001_ldxp(a, ok) + pooler_m001_ldxp(a + 16, ok)
        return pooler_m001_ldx(a) + pooler_m001_ldx(a + 16)

    @cute.jit
    def __call__(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32,
                 stream: cuda.CUstream):
        bounds = {'min_blocks_per_mp': self.minb} if self.minb else {}
        self.kernel(wb, x, y, esc, base4).launch(grid=(self.ctas, 1, 1), block=(self.nt, 1, 1),
                                                 max_number_threads=(self.nt, 1, 1), smem=self.smem, stream=stream,
                                                 **bounds)

    @cute.kernel
    def kernel(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        wri = warp % self.wr
        wki = warp // self.wr
        gw = cta * self.nw + warp
        ustep = self.g * self.ws
        wbase = wb.iterator.toint() + cutlass.Int64(gw * self.ws + lane * 16)
        xrow = lane >> 2
        if cutlass.const_expr(self.ntok < 8):
            xrow = (lane >> 2) % self.ntok
        xbase = x.iterator.toint() + cutlass.Int64((xrow * self.k + wki * (self.ku * 64) + (lane & 3) * 16) * 2)
        my_e = pooler_m001_ld1(esc.iterator.toint() + cutlass.Int64((gw * 32 + lane) * 4))
        W, X = {}, {}

        def load_unit(s, r):
            return [pooler_m001_ldw(wbase + s * ustep + r * 1536 + l * 512) for l in range(3)]

        def load_w(s):
            W[s] = [load_unit(s, r) for r in range(self.rt)]

        def decode(u):
            lw, cw = u[0] + u[1], u[2]
            a = []
            for q in cutlass.range_constexpr(4):
                h0 = (cw[q] & pooler_m001_U32(0x87878787)) + base4
                h1 = (pooler_m001_rotl4(cw[q]) & pooler_m001_U32(0x87878787)) + base4
                a += [pooler_m001_prmt(lw[2 * q], h0, 0x5140), pooler_m001_prmt(lw[2 * q], h0, 0x7362),
                      pooler_m001_prmt(lw[2 * q + 1], h1, 0x5140), pooler_m001_prmt(lw[2 * q + 1], h1, 0x7362)]
            return a

        def mmas(r, a, xs):
            for n in cutlass.range_constexpr(self.mq):
                b = xs[n % self.xs]
                o = 4 * (r * self.mt + n)
                c = acc[o:o + 4]
                for q in cutlass.range_constexpr(4):
                    c = pooler_m001_mma(c, a[4 * q:4 * q + 4], b[2 * q], b[2 * q + 1])
                acc[o:o + 4] = c

        for s in cutlass.range_constexpr(self.st):
            load_w(s)
            if cutlass.const_expr(self.cut & 1):
                pooler_m001_cut(base4)
        acc = [pooler_m001_F32(0.0)] * (4 * self.mt * self.rt)
        ep = pooler_m001_U32(0)
        nxt = pooler_m001_U32(cute.arch.shuffle_sync(my_e, 0))
        for s in cutlass.range_constexpr(self.ku):
            if cutlass.const_expr(self.dq == 0):
                A = [decode(W[s][r]) for r in range(self.rt)]
                X[s] = [self.xfrag(xbase, n, s, lane) for n in range(self.xs)]
                if cutlass.const_expr(s + self.st < self.ku):
                    load_w(s + self.st)
                    if cutlass.const_expr(self.cut & 1):
                        pooler_m001_cut(base4)
                for r in cutlass.range_constexpr(self.rt):
                    A[r], ep, nxt = pooler_m001_patch(A[r], ep, nxt, my_e, s * self.rt + r)
                for r in cutlass.range_constexpr(self.rt):
                    mmas(r, A[r], X[s])
            else:
                if cutlass.const_expr(self.cut & 2):
                    pooler_m001_cut(base4)
                X[s] = [self.xfrag(xbase, n, s, lane) for n in range(self.xs)]
                for r in cutlass.range_constexpr(self.rt):
                    a = decode(W[s][r])
                    if cutlass.const_expr(self.dq == 2 and s + self.st < self.ku):
                        W.setdefault(s + self.st, [None] * self.rt)[r] = load_unit(s + self.st, r)
                        if cutlass.const_expr(self.cut & 1):
                            pooler_m001_cut(base4)
                    a, ep, nxt = pooler_m001_patch(a, ep, nxt, my_e, s * self.rt + r)
                    mmas(r, a, X[s])
                    if cutlass.const_expr(self.dq == 1 and s + self.st < self.ku):
                        W.setdefault(s + self.st, [None] * self.rt)[r] = load_unit(s + self.st, r)
                        if cutlass.const_expr(self.cut & 1):
                            pooler_m001_cut(base4)
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=16)
        sb = pooler_m001_U32(sm.toint())
        for r in cutlass.range_constexpr(self.rt):
            for n in cutlass.range_constexpr(self.mt):
                o = 4 * (r * self.mt + n)
                pooler_m001_sts4(sb + pooler_m001_U32((wki * self.ni + ((wri * self.rt + r) * self.mt + n) * 32 + lane) * 16), acc[o:o + 4])
        cute.arch.sync_threads()
        for i0 in cutlass.range_constexpr(0, self.ni * 4, self.nt):
            i = tid + i0
            if i < self.ni * 4:
                e_slot, e_c = i >> 2, i & 3
                e_ln, e_rest = e_slot & 31, e_slot >> 5
                e_n, e_vr = e_rest % self.mt, e_rest // self.mt
                tok = e_n * 8 + 2 * (e_ln & 3) + (e_c & 1)
                if tok < self.ntok:
                    v = pooler_m001_lds(sb + pooler_m001_U32(i * 4))
                    for p in cutlass.range_constexpr(1, self.wk):
                        v = v + pooler_m001_lds(sb + pooler_m001_U32((p * self.ni * 4 + i) * 4))
                    row = (cta * self.vr + e_vr) * 16 + (e_ln >> 2) + 8 * (e_c >> 1)
                    pooler_m001_stg(y.iterator.toint() + cutlass.Int64((tok * self.n + row) * 2), v)


def pooler_m001_pack(w, cfg):
    op = pooler_m001_Gemv(cfg)
    n, k = op.n, op.k
    assert tuple(w.shape) == (n, k)
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)
    hi7 = (v >> 8) & 127
    hist = torch.bincount(hi7.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = hi7 - base
    inwin = (d >= 0) & (d < 8)
    f = (torch.where(inwin, d, torch.zeros_like(d)) | (((v >> 15) & 1) << 7)).long().view(n // 16, k // 64, 32, 4, 2, 4)
    sh = torch.arange(4, device=w.device).long() * 8
    lo4, hi4 = (f[..., 0, :] << sh).sum(-1), (f[..., 1, :] << sh).sum(-1)
    code = (lo4 | (((hi4 >> 4) | (hi4 << 28)) & 0xFFFFFFFF)).to(torch.int64)
    code = torch.where(code >= 2 ** 31, code - 2 ** 32, code).to(torch.int32).contiguous().view(torch.uint8)
    lo = (v & 255).to(torch.uint8)
    units = torch.stack([lo[..., :16], lo[..., 16:], code.view(n // 16, k // 64, 32, 16)], dim=2).reshape(n // 16, k // 64, 1536)
    s_i = torch.arange(op.ku, device=w.device).view(op.ku, 1, 1)
    gw = torch.arange(op.g, device=w.device).view(1, op.g, 1)
    r_i = torch.arange(op.rt, device=w.device).view(1, 1, op.rt)
    cta, warp = gw // op.nw, gw % op.nw
    rtile = (cta * op.wr + warp % op.wr) * op.rt + r_i
    ch = (warp // op.wr) * op.ku + s_i
    shp = (op.ku, op.g, op.rt)
    stream = units[rtile.expand(shp).reshape(-1), ch.expand(shp).reshape(-1)].contiguous().view(-1)
    esc = torch.full((op.g, pooler_m001_CAP), -1, dtype=torch.int64, device=w.device)
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    if er.numel():
        e_gw = (er // op.vr) * op.nw + (ec // op.ku) * op.wr + (er % op.vr) // op.rt
        e_s = (ec % op.ku) * op.rt + er % op.rt
        order = torch.argsort(e_gw * 64 + e_s)
        e_gw, e_s, el, ev, x7 = e_gw[order], e_s[order], el[order], ev[order], (hi7[er, ec, el, ev] ^ base)[order]
        cnt = torch.bincount(e_gw, minlength=op.g)
        if int(cnt.max()) > pooler_m001_CAP:
            return None
        rank = torch.arange(e_gw.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[e_gw]
        esc[e_gw, rank] = e_s << 26 | el << 21 | (ev >> 1) << 17 | (ev & 1) << 16 | x7
    esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).to(torch.int32).view(-1).contiguous()
    return stream, esc, base * 0x01010101


def pooler_m001_compile(op):
    return cute.compile(op, gc_fake(cutlass.Uint8, (op.n * op.k * 3 // 2,)), gc_fake(cutlass.BFloat16, (op.ntok, op.k)),
                        gc_fake(cutlass.BFloat16, (op.ntok, op.n)), gc_fake(cutlass.Int32, (op.g * pooler_m001_CAP,)),
                        cutlass.Uint32(0), cuda.CUstream(0), options=pooler_m001_OPTS)


def pooler_m001_build(weight, m, cfg, cls=None):
    op = (cls or pooler_m001_Gemv)(cfg)
    if m != op.ntok or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (op.n, op.k):
        return None
    packed = pooler_m001_pack(weight, cfg)
    if packed is None:
        return None
    stream, esc, base4 = packed
    fn = pooler_m001_compile(op)
    cs, ce, b4 = from_dlpack(stream, assumed_align=16), from_dlpack(esc, assumed_align=16), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((m, op.n), dtype=torch.bfloat16, device=x.device)
        fn(cs, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), ce, b4,
           cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner.held = (stream, esc)
    return runner

pooler_m001_CFG = (1, 1, 1, 16, 1, 2, 0, 1, 4096, 8192, 0)


def pooler_m001_entry(weight, m=None, n=None, k=None):
    if (m, n, k) != (1, pooler_m001_N, pooler_m001_K):
        return None
    return pooler_m001_build(weight[:pooler_m001_N], 1, pooler_m001_CFG)





o_m008s_N, o_m008s_K = 8192, 1024
o_m008s_CAP = 32
o_m008s_OPTS = "--ptxas-options=--register-usage-level=8"
o_m008s_U32, o_m008s_F32 = cutlass.Uint32, cutlass.Float32


def o_m008s_iasm(ret, code, cons, *vals, loc=None, ip=None):
    return gc_llvm.inline_asm(ret, [v.ir_value(loc=loc, ip=ip) for v in vals], code, cons, loc=loc, ip=ip)


def o_m008s_struct(n, t='i32'):
    return gc_ir.Type.parse('!llvm.struct<(' + ','.join([t] * n) + ')>')


def o_m008s_unpack(st, n, typ, loc=None, ip=None):
    return [typ(gc_llvm.extractvalue(typ.mlir_type, st, [i], loc=loc, ip=ip)) for i in range(n)]


@gc_op
def o_m008s_ldw(addr, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m008s_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                            'ld.global.nc.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l',
                            has_side_effects=True, loc=loc, ip=ip)
    return o_m008s_unpack(st, 4, o_m008s_U32, loc, ip)


@gc_op
def o_m008s_ldx(addr, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m008s_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                            'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', has_side_effects=True,
                            loc=loc, ip=ip)
    return o_m008s_unpack(st, 4, o_m008s_U32, loc, ip)


@gc_op
def o_m008s_ldxp(addr, ok, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m008s_struct(4), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), o_m008s_U32(ok).ir_value(loc=loc, ip=ip)],
                            '{ .reg .pred p; setp.ne.u32 p, $5, 0; mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; '
                            'mov.u32 $3, 0; @p ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4]; }', '=r,=r,=r,=r,l,r',
                            has_side_effects=True, loc=loc, ip=ip)
    return o_m008s_unpack(st, 4, o_m008s_U32, loc, ip)


@gc_op
def o_m008s_ld1(addr, *, loc=None, ip=None):
    return o_m008s_U32(gc_llvm.inline_asm(o_m008s_U32.mlir_type, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                                      'ld.global.nc.u32 $0, [$1];', '=r,l', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def o_m008s_cut(key, *, loc=None, ip=None):
    gc_asm('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; '
           'trap; Z${:uid}: }', 'r,~{memory}', o_m008s_U32(key), loc=loc, ip=ip)


@gc_op
def o_m008s_rotl4(a, *, loc=None, ip=None):
    return o_m008s_U32(o_m008s_iasm(o_m008s_U32.mlir_type, 'shf.l.wrap.b32 $0, $1, $1, 4;', '=r,r', a, loc=loc, ip=ip))


@gc_op
def o_m008s_prmt(a, b, sel, *, loc=None, ip=None):
    return o_m008s_U32(o_m008s_iasm(o_m008s_U32.mlir_type, f'prmt.b32 $0, $1, $2, {sel};', '=r,r,r', a, b, loc=loc, ip=ip))


@gc_op
def o_m008s_mma(c, a, b0, b1, *, loc=None, ip=None):
    st = o_m008s_iasm(o_m008s_struct(4, 'f32'), 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, '
                  '{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};', '=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3', *a, b0, b1, *c,
                  loc=loc, ip=ip)
    return o_m008s_unpack(st, 4, o_m008s_F32, loc, ip)


@gc_op
def o_m008s_sts4(addr, v, *, loc=None, ip=None):
    gc_asm('st.shared.v4.f32 [$0], {$1,$2,$3,$4};', 'r,f,f,f,f,~{memory}', o_m008s_U32(addr), *v, loc=loc, ip=ip)


@gc_op
def o_m008s_lds(addr, *, loc=None, ip=None):
    return o_m008s_F32(gc_llvm.inline_asm(o_m008s_F32.mlir_type, [o_m008s_U32(addr).ir_value(loc=loc, ip=ip)], 'ld.shared.f32 $0, [$1];',
                                      '=f,r', has_side_effects=True, loc=loc, ip=ip))


@gc_op
def o_m008s_stg(addr, v, *, loc=None, ip=None):
    gc_asm('{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }', 'l,f,~{memory}', cutlass.Int64(addr), v,
           loc=loc, ip=ip)


def o_m008s_patch_asm(u):
    s = ['{', '.reg .pred p, h;', '.reg .b32 t, rg, xr, me;', 'mov.b32 me, $18;', 'L${:uid}:', 'shr.u32 t, $17, 26;',
         f'setp.ne.u32 p, t, {u};', '@p bra D${:uid};', 'bfe.u32 t, $17, 21, 5;', 'mov.u32 rg, %laneid;',
         'setp.eq.u32 p, t, rg;', 'bfe.u32 rg, $17, 17, 4;', 'and.b32 xr, $17, 127;', 'shl.b32 xr, xr, 8;',
         'and.b32 t, $17, 65536;', 'setp.ne.u32 h, t, 0;', '@h shl.b32 xr, xr, 16;', 'selp.b32 xr, xr, 0, p;']
    for r in range(16):
        s += [f'setp.eq.u32 p, rg, {r};', f'@p xor.b32 ${r}, ${r}, xr;']
    s += ['add.u32 $16, $16, 1;', 'setp.lt.u32 p, $16, 32;', 'shfl.sync.idx.b32 $17, me, $16, 31, -1;',
          '@!p mov.b32 $17, -1;', 'bra L${:uid};', 'D${:uid}:', '}']
    return '\n'.join(s)


@gc_op
def o_m008s_patch(a, ep, nxt, my_e, u, *, loc=None, ip=None):
    st = gc_llvm.inline_asm(o_m008s_struct(18), [v.ir_value(loc=loc, ip=ip) for v in (my_e, *a, ep, nxt)],
                            o_m008s_patch_asm(u), ','.join(['=r'] * 18 + ['r'] + [str(i) for i in range(18)]),
                            has_side_effects=True, loc=loc, ip=ip)
    v = o_m008s_unpack(st, 18, o_m008s_U32, loc, ip)
    return v[:16], v[16], v[17]


class o_m008s_Gemv:

    def __init__(self, cfg):
        self.mt, self.rt, self.wr, self.wk, self.st, self.minb, self.cut, self.ntok, self.n, self.k, self.dq = cfg
        self.nw = self.wr * self.wk
        self.nt = 32 * self.nw
        self.ku = self.k // (64 * self.wk)
        self.vr = self.wr * self.rt
        self.ctas = self.n // (16 * self.vr)
        assert self.n % (16 * self.vr) == 0 and self.k % (64 * self.wk) == 0
        assert self.ku * self.rt < 63
        assert 8 * (self.mt - 1) < self.ntok <= 8 * self.mt
        self.g = self.ctas * self.nw
        self.ws = self.rt * 1536
        self.ni = self.vr * self.mt * 32
        self.smem = self.wk * self.ni * 16
        self.xs = self.mt
        self.mq = self.mt

    def xfrag(self, xbase, n, s, lane):
        a = xbase + (n * 8 * self.k + s * 64) * 2
        if cutlass.const_expr(self.ntok < 8 * self.mt and n == self.mt - 1):
            ok = o_m008s_U32((lane >> 2) < self.ntok - 8 * n)
            return o_m008s_ldxp(a, ok) + o_m008s_ldxp(a + 16, ok)
        return o_m008s_ldx(a) + o_m008s_ldx(a + 16)

    @cute.jit
    def __call__(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32,
                 stream: cuda.CUstream):
        bounds = {'min_blocks_per_mp': self.minb} if self.minb else {}
        self.kernel(wb, x, y, esc, base4).launch(grid=(self.ctas, 1, 1), block=(self.nt, 1, 1),
                                                 max_number_threads=(self.nt, 1, 1), smem=self.smem, stream=stream,
                                                 **bounds)

    @cute.kernel
    def kernel(self, wb: cute.Tensor, x: cute.Tensor, y: cute.Tensor, esc: cute.Tensor, base4: cutlass.Uint32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        wri = warp % self.wr
        wki = warp // self.wr
        gw = cta * self.nw + warp
        ustep = self.g * self.ws
        wbase = wb.iterator.toint() + cutlass.Int64(gw * self.ws + lane * 16)
        xrow = lane >> 2
        if cutlass.const_expr(self.ntok < 8):
            xrow = (lane >> 2) % self.ntok
        xbase = x.iterator.toint() + cutlass.Int64((xrow * self.k + wki * (self.ku * 64) + (lane & 3) * 16) * 2)
        my_e = o_m008s_ld1(esc.iterator.toint() + cutlass.Int64((gw * 32 + lane) * 4))
        W, X = {}, {}

        def load_unit(s, r):
            return [o_m008s_ldw(wbase + s * ustep + r * 1536 + l * 512) for l in range(3)]

        def load_w(s):
            W[s] = [load_unit(s, r) for r in range(self.rt)]

        def decode(u):
            lw, cw = u[0] + u[1], u[2]
            a = []
            for q in cutlass.range_constexpr(4):
                h0 = (cw[q] & o_m008s_U32(0x87878787)) + base4
                h1 = (o_m008s_rotl4(cw[q]) & o_m008s_U32(0x87878787)) + base4
                a += [o_m008s_prmt(lw[2 * q], h0, 0x5140), o_m008s_prmt(lw[2 * q], h0, 0x7362),
                      o_m008s_prmt(lw[2 * q + 1], h1, 0x5140), o_m008s_prmt(lw[2 * q + 1], h1, 0x7362)]
            return a

        def mmas(r, a, xs):
            for n in cutlass.range_constexpr(self.mq):
                b = xs[n % self.xs]
                o = 4 * (r * self.mt + n)
                c = acc[o:o + 4]
                for q in cutlass.range_constexpr(4):
                    c = o_m008s_mma(c, a[4 * q:4 * q + 4], b[2 * q], b[2 * q + 1])
                acc[o:o + 4] = c

        for s in cutlass.range_constexpr(self.st):
            load_w(s)
            if cutlass.const_expr(self.cut & 1):
                o_m008s_cut(base4)
        acc = [o_m008s_F32(0.0)] * (4 * self.mt * self.rt)
        ep = o_m008s_U32(0)
        nxt = o_m008s_U32(cute.arch.shuffle_sync(my_e, 0))
        for s in cutlass.range_constexpr(self.ku):
            if cutlass.const_expr(self.dq == 0):
                A = [decode(W[s][r]) for r in range(self.rt)]
                X[s] = [self.xfrag(xbase, n, s, lane) for n in range(self.xs)]
                if cutlass.const_expr(s + self.st < self.ku):
                    load_w(s + self.st)
                    if cutlass.const_expr(self.cut & 1):
                        o_m008s_cut(base4)
                for r in cutlass.range_constexpr(self.rt):
                    A[r], ep, nxt = o_m008s_patch(A[r], ep, nxt, my_e, s * self.rt + r)
                for r in cutlass.range_constexpr(self.rt):
                    mmas(r, A[r], X[s])
            else:
                if cutlass.const_expr(self.cut & 2):
                    o_m008s_cut(base4)
                X[s] = [self.xfrag(xbase, n, s, lane) for n in range(self.xs)]
                for r in cutlass.range_constexpr(self.rt):
                    a = decode(W[s][r])
                    if cutlass.const_expr(self.dq == 2 and s + self.st < self.ku):
                        W.setdefault(s + self.st, [None] * self.rt)[r] = load_unit(s + self.st, r)
                        if cutlass.const_expr(self.cut & 1):
                            o_m008s_cut(base4)
                    a, ep, nxt = o_m008s_patch(a, ep, nxt, my_e, s * self.rt + r)
                    mmas(r, a, X[s])
                    if cutlass.const_expr(self.dq == 1 and s + self.st < self.ku):
                        W.setdefault(s + self.st, [None] * self.rt)[r] = load_unit(s + self.st, r)
                        if cutlass.const_expr(self.cut & 1):
                            o_m008s_cut(base4)
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=16)
        sb = o_m008s_U32(sm.toint())
        for r in cutlass.range_constexpr(self.rt):
            for n in cutlass.range_constexpr(self.mt):
                o = 4 * (r * self.mt + n)
                o_m008s_sts4(sb + o_m008s_U32((wki * self.ni + ((wri * self.rt + r) * self.mt + n) * 32 + lane) * 16), acc[o:o + 4])
        cute.arch.sync_threads()
        for i0 in cutlass.range_constexpr(0, self.ni * 4, self.nt):
            i = tid + i0
            if i < self.ni * 4:
                e_slot, e_c = i >> 2, i & 3
                e_ln, e_rest = e_slot & 31, e_slot >> 5
                e_n, e_vr = e_rest % self.mt, e_rest // self.mt
                tok = e_n * 8 + 2 * (e_ln & 3) + (e_c & 1)
                if tok < self.ntok:
                    v = o_m008s_lds(sb + o_m008s_U32(i * 4))
                    for p in cutlass.range_constexpr(1, self.wk):
                        v = v + o_m008s_lds(sb + o_m008s_U32((p * self.ni * 4 + i) * 4))
                    row = (cta * self.vr + e_vr) * 16 + (e_ln >> 2) + 8 * (e_c >> 1)
                    o_m008s_stg(y.iterator.toint() + cutlass.Int64((tok * self.n + row) * 2), v)


def o_m008s_pack(w, cfg):
    op = o_m008s_Gemv(cfg)
    n, k = op.n, op.k
    assert tuple(w.shape) == (n, k)
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)
    hi7 = (v >> 8) & 127
    hist = torch.bincount(hi7.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = hi7 - base
    inwin = (d >= 0) & (d < 8)
    f = (torch.where(inwin, d, torch.zeros_like(d)) | (((v >> 15) & 1) << 7)).long().view(n // 16, k // 64, 32, 4, 2, 4)
    sh = torch.arange(4, device=w.device).long() * 8
    lo4, hi4 = (f[..., 0, :] << sh).sum(-1), (f[..., 1, :] << sh).sum(-1)
    code = (lo4 | (((hi4 >> 4) | (hi4 << 28)) & 0xFFFFFFFF)).to(torch.int64)
    code = torch.where(code >= 2 ** 31, code - 2 ** 32, code).to(torch.int32).contiguous().view(torch.uint8)
    lo = (v & 255).to(torch.uint8)
    units = torch.stack([lo[..., :16], lo[..., 16:], code.view(n // 16, k // 64, 32, 16)], dim=2).reshape(n // 16, k // 64, 1536)
    s_i = torch.arange(op.ku, device=w.device).view(op.ku, 1, 1)
    gw = torch.arange(op.g, device=w.device).view(1, op.g, 1)
    r_i = torch.arange(op.rt, device=w.device).view(1, 1, op.rt)
    cta, warp = gw // op.nw, gw % op.nw
    rtile = (cta * op.wr + warp % op.wr) * op.rt + r_i
    ch = (warp // op.wr) * op.ku + s_i
    shp = (op.ku, op.g, op.rt)
    stream = units[rtile.expand(shp).reshape(-1), ch.expand(shp).reshape(-1)].contiguous().view(-1)
    esc = torch.full((op.g, o_m008s_CAP), -1, dtype=torch.int64, device=w.device)
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    if er.numel():
        e_gw = (er // op.vr) * op.nw + (ec // op.ku) * op.wr + (er % op.vr) // op.rt
        e_s = (ec % op.ku) * op.rt + er % op.rt
        order = torch.argsort(e_gw * 64 + e_s)
        e_gw, e_s, el, ev, x7 = e_gw[order], e_s[order], el[order], ev[order], (hi7[er, ec, el, ev] ^ base)[order]
        cnt = torch.bincount(e_gw, minlength=op.g)
        if int(cnt.max()) > o_m008s_CAP:
            return None
        rank = torch.arange(e_gw.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[e_gw]
        esc[e_gw, rank] = e_s << 26 | el << 21 | (ev >> 1) << 17 | (ev & 1) << 16 | x7
    esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).to(torch.int32).view(-1).contiguous()
    return stream, esc, base * 0x01010101


def o_m008s_compile(op):
    return cute.compile(op, gc_fake(cutlass.Uint8, (op.n * op.k * 3 // 2,)), gc_fake(cutlass.BFloat16, (op.ntok, op.k)),
                        gc_fake(cutlass.BFloat16, (op.ntok, op.n)), gc_fake(cutlass.Int32, (op.g * o_m008s_CAP,)),
                        cutlass.Uint32(0), cuda.CUstream(0), options=o_m008s_OPTS)


def o_m008s_build(weight, m, cfg, cls=None):
    op = (cls or o_m008s_Gemv)(cfg)
    if m != op.ntok or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (op.n, op.k):
        return None
    packed = o_m008s_pack(weight, cfg)
    if packed is None:
        return None
    stream, esc, base4 = packed
    fn = o_m008s_compile(op)
    cs, ce, b4 = from_dlpack(stream, assumed_align=16), from_dlpack(esc, assumed_align=16), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((m, op.n), dtype=torch.bfloat16, device=x.device)
        fn(cs, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), ce, b4,
           cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    runner.held = (stream, esc)
    return runner

o_m008s_CFG = (1, 1, 1, 8, 2, 4, 0, 8, 8192, 1024, 1)


def o_m008s_entry(weight, m=None, n=None, k=None):
    if (m, n, k) != (8, o_m008s_N, o_m008s_K):
        return None
    return o_m008s_build(weight[:o_m008s_N], 8, o_m008s_CFG)




route_SCORED = {
    ('qkv_gate', 1): build_qkv_gate_m001,
    ('o', 1): o_m001_entry,
    ('pooler', 1): pooler_m001_entry,
    ('unpooler', 1): build_unpooler_m001,
    ('router', 1): build_router_m001,
    ('qkv_gate', 8): qkv_gate_m008_entry,
    ('qkv_gate', 16): build_qkv_gate_m016,
    ('qkv_gate', 32): build_qkv_gate_m032,
    ('qkv_gate', 128): build_qkv_gate_m128,
    ('qkv_gate', 256): build_qkv_gate_m256,
    ('o', 8): o_m008s_entry,
    ('o', 16): o_m016_entry,
    ('o', 32): o32y_build,
    ('o', 128): build_o_m128,
    ('o', 256): build_o_m256,
    ('pooler', 8): pooler_m008_entry,
    ('pooler', 16): pooler_m016_entry,
    ('pooler', 32): build_pooler_m032,
    ('pooler', 128): build_pooler_m128,
    ('pooler', 256): build_pooler_m256,
    ('unpooler', 8): build_unpooler_m008,
    ('unpooler', 16): build_unpooler_m016,
    ('unpooler', 32): build_unpooler_m032,
    ('unpooler', 128): build_unpooler_m128,
    ('unpooler', 256): build_unpooler_m256,
    ('router', 8): build_router_m008,
    ('router', 16): build_router_m016,
    ('router', 32): router_m032_build,
    ('router', 128): build_router_m128,
    ('router', 256): build_router_m256,
}
route_BASE = {
    ('router', 32): build_router_m032,
    ('o', 32): build_o_m032,
    ('pooler', 8): build_pooler_m008,
    ('pooler', 16): build_pooler_m016,
    ('qkv_gate', 8): build_qkv_gate_m008,
    ('o', 16): build_o_m016,
    ('o', 1): build_o_m001,
    ('pooler', 1): build_pooler_m001,
    ('o', 8): build_o_m008
}


import gc
from cutlass.base_dsl import dsl_user_op as gen_op
from cutlass._mlir.dialects import llvm as gen_llvm

route_NK = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096),
            "router": (256, 8192)}


def gen_ptr(t, dtype=cutlass.BFloat16):
    return cute.runtime.make_ptr(dtype, t.data_ptr() if t is not None else 0, cute.AddressSpace.gmem, assumed_align=16)


def gen_stream(x):
    return cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)


class gen_Gemm:

    def __init__(self, n, k, clusters):
        self.n, self.k, self.clusters = n, k, clusters
        self.g = unpooler_m256_PersistentGemm(cutlass.Float32, (128, 128), (2, 1), 1, True)

    @cute.jit
    def __call__(self, xp: cute.Pointer, wp: cute.Pointer, yp: cute.Pointer, m: cutlass.Int32, stream: cuda.CUstream):
        k, n = self.k, self.n
        self.g(cute.make_tensor(xp, cute.make_layout((m, k, 1), stride=(k, 1, k))),
               cute.make_tensor(wp, cute.make_layout((n, k, 1), stride=(k, 1, k))),
               cute.make_tensor(yp, cute.make_layout((m, n, 1), stride=(n, 1, n))), self.clusters, stream)


def gen_gemm_compile(n, k, clusters):
    p = gen_ptr(None)
    return cute.compile(gen_Gemm(n, k, clusters), p, p, p, cutlass.Int32(0), make_fake_stream())


def gen_gemm_runner(weight, n, k, clusters):
    fn, w = gen_gemm_compile(n, k, clusters), weight[:n]

    def runner(x):
        y = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
        fn(gen_ptr(x), gen_ptr(w), gen_ptr(y), x.shape[0], gen_stream(x))
        return y
    runner.keep = w
    return runner


@gen_op
def near_expect_tx(bar, nbytes, *, loc=None, ip=None):
    gc_asm('mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [$0], $1;', 'r,r,~{memory}', gc_u32(bar, loc, ip),
           cutlass.Int32(nbytes), loc=loc, ip=ip)


@gen_op
def near_mapa(addr, rank, *, loc=None, ip=None):
    return gc_asm('mapa.shared::cluster.u32 $0, $1, $2;', '=r,r,r', addr, rank, res=(cutlass.Uint32,), loc=loc, ip=ip)


@gen_op
def near_ld8(addr, cluster, *, loc=None, ip=None):
    sp = 'shared::cluster' if cluster else 'shared'
    return gc_asm(f'ld.{sp}.v4.f32 {{$0,$1,$2,$3}}, [$8]; ld.{sp}.v4.f32 {{$4,$5,$6,$7}}, [$8+16];',
                  '=f,=f,=f,=f,=f,=f,=f,=f,r,~{memory}', addr, res=(cutlass.Float32,) * 8, loc=loc, ip=ip)


@gen_op
def near_pack(lo, hi, *, loc=None, ip=None):
    return gc_asm('cvt.rn.bf16x2.f32 $0, $1, $2;', '=r,f,f', hi, lo, res=(cutlass.Uint32,), loc=loc, ip=ip)


@gen_op
def near_stsm(addr, r, *, loc=None, ip=None):
    gc_asm('stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [$0], {$1, $2, $3, $4};', 'r,r,r,r,r,~{memory}', addr, *r,
           loc=loc, ip=ip)


@gen_op
def near_stsm2(addr, r, *, loc=None, ip=None):
    gc_asm('stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [$0], {$1, $2};', 'r,r,r,~{memory}', addr, *r, loc=loc, ip=ip)


@gen_op
def near_cp16(src, dst, *, loc=None, ip=None):
    gc_asm('{ .reg .b32 a,b,c,d; ld.shared.v4.b32 {a,b,c,d}, [$0]; st.global.v4.b32 [$1], {a,b,c,d}; }', 'r,l,~{memory}',
           src, dst.toint(loc=loc, ip=ip), loc=loc, ip=ip)


@gen_op
def near_st8(ptr, v, *, loc=None, ip=None):
    gc_asm('{ .reg .b32 a,b,c,d; cvt.rn.bf16x2.f32 a, $2, $1; cvt.rn.bf16x2.f32 b, $4, $3; '
           'cvt.rn.bf16x2.f32 c, $6, $5; cvt.rn.bf16x2.f32 d, $8, $7; st.global.v4.b32 [$0], {a,b,c,d}; }',
           'l,f,f,f,f,f,f,f,f,~{memory}', ptr.toint(loc=loc, ip=ip), *v, loc=loc, ip=ip)


class near_Gemm:

    def __init__(self, bm, bn, s, bx=32, wn=1, bk=64):
        self.bm, self.bn, self.s, self.bx, self.wn, self.bk = bm, bn, s, bx, wn, bk
        self.wgs = bm // 64 * wn
        self.na = bn // wn if bn // wn <= 256 else bn // 2
        assert self.na <= 256 and (wn == 1 or self.na == bn // wn)
        self.regs = min(232, (65536 - 128 * 40) // (128 * self.wgs) // 8 * 8)
        self.ldw = bm + 4
        stage = (bm + bn) * bk * 2
        self.stages = min((utils.get_smem_capacity_in_bytes('sm_90') - 2048) // stage, 16)
        assert bn * (self.ldw * 4 if s > 1 else (bm + 8) * 2) <= self.stages * stage
        assert bn % bx == 0 and bx % 8 == 0 and bx <= 256 and bn % (8 * wn) == 0

    @cute.jit
    def __call__(self, wp: cute.Pointer, xp: cute.Pointer, yp: cute.Pointer, m: cutlass.Int32, n: cutlass.Int32,
                 k: cutlass.Int32, stream: cuda.CUstream):
        bm, bn, bk = self.bm, self.bn, self.bk
        bf = cutlass.BFloat16
        w = cute.make_tensor(wp, cute.make_layout((n, k), stride=(k, 1)))
        x = cute.make_tensor(xp, cute.make_layout((m, k), stride=(k, 1)))
        atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR, bf, 64), bf)
        sa = cute.tile_to_shape(atom, (bm, bk, self.stages), order=(0, 1, 2))
        sb = cute.tile_to_shape(atom, (bn, bk, self.stages), order=(0, 1, 2))
        op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
        tma_a, ta = cute.nvgpu.cpasync.make_tiled_tma_atom(op, w, cute.slice_(sa, (None, None, 0)), (bm, bk))
        tma_b, _ = cute.nvgpu.cpasync.make_tiled_tma_atom(op, x, cute.tile_to_shape(atom, (self.bx, 64), order=(0, 1)),
                                                          (self.bx, 64))
        kmaj = cute.nvgpu.warpgroup.OperandMajorMode.K
        mma = sm90_utils.make_trivial_tiled_mma(bf, bf, kmaj, kmaj, cutlass.Float32, (bm // 64, self.wn, 1),
                                                tiler_mn=(64, self.na))

        @cute.struct
        class Storage:
            bars: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            sA: cute.struct.Align[cute.struct.MemRange[bf, cute.cosize(sa)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[bf, cute.cosize(sb)], 1024]
        self.storage = Storage
        grid = ((m + bn - 1) // bn, n // bm, self.s)
        if cutlass.const_expr(self.s > 1):
            self.kernel(tma_a, ta, tma_b, yp, m, n, k, mma, sa, sb).launch(
                grid=grid, block=(128 * (1 + self.wgs), 1, 1), cluster=(1, 1, self.s), min_blocks_per_mp=1,
                max_number_threads=[128 * (1 + self.wgs), 1, 1], stream=stream)
        else:
            self.kernel(tma_a, ta, tma_b, yp, m, n, k, mma, sa, sb).launch(
                grid=grid, block=(128 * (1 + self.wgs), 1, 1), min_blocks_per_mp=1,
                max_number_threads=[128 * (1 + self.wgs), 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, tma_a: cute.CopyAtom, mA: cute.Tensor, tma_b: cute.CopyAtom, yp: cute.Pointer, m: cutlass.Int32,
               n: cutlass.Int32, k: cutlass.Int32, mma: cute.TiledMma, sa: cute.ComposedLayout,
               sb: cute.ComposedLayout):
        bm, bn, bk, s, ldw, bx = self.bm, self.bn, self.bk, self.s, self.ldw, self.bx
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bt, bw, ks = cute.arch.block_idx()
        st = cutlass.utils.SmemAllocator().allocate(self.storage)
        bars = st.bars.data_ptr()
        if warp == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_b)
        pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=bars, num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * self.wgs),
            tx_count=bm * bk * 2, cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)))
        sA = st.sA.get_tensor(sa.outer, swizzle=sa.inner)
        sB = st.sB.get_tensor(sb.outer, swizzle=sb.inner)
        gA = cute.local_tile(mA, (bm, bk), (bw, None))
        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 2),
                                                      cute.group_modes(gA, 0, 2))
        kt_all = k // bk
        kt0 = ks * kt_all // s
        kt1 = (ks + 1) * kt_all // s
        row0 = bt * bn
        nsub = cutlass.max(cutlass.min(bn, m - row0) + bx - 1, 0) // bx
        wg = cute.arch.make_warp_uniform(tidx // 128)
        stg = st.sA.data_ptr()
        stg_u32 = gc_u32(stg)
        if wg == 0:
            cute.arch.setmaxregister_decrease(40)
            if warp == 0:
                lane = cute.arch.lane_idx()
                desc = gc_tma_desc(tma_b, bars)
                sbp = st.sB.data_ptr()
                prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for kt in cutlass.range(kt0, kt1, unroll=1):
                    pipe.producer_acquire(prod)
                    bar = pipe.producer_get_barrier(prod)
                    if lane == 0:
                        near_expect_tx(bar, nsub * (bx * bk * 2))
                    cute.copy(tma_a, tAgA[None, kt], tAsA[None, prod.index], tma_bar_ptr=bar)
                    if lane == 0:
                        dst = sbp + prod.index * (bn * bk)
                        for q in cutlass.range_constexpr(bk // 64):
                            for j in cutlass.range(nsub, unroll=1):
                                gc_tma2d(dst + (q * bn * 64 + j * bx * 64), desc, kt * bk + q * 64,
                                         cutlass.min(row0 + bx * j, m - bx), bar)
                    pipe.producer_commit(prod)
                    prod.advance()
        else:
            cute.arch.setmaxregister_increase(self.regs)
            tc = tidx - 128
            thr = mma.get_slice(tc)
            tCrA = mma.make_fragment_A(thr.partition_A(sA))
            tCrB = mma.make_fragment_B(thr.partition_B(sB))
            tCcC = thr.partition_C(cute.make_identity_tensor((bm, bn)))
            acc = cute.make_rmem_tensor(tCcC.shape, cutlass.Float32)
            acc.fill(0.0)
            nkb = cute.size(tCrA, mode=[2])
            rd = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            rl = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.fence()
            pipe.consumer_wait(rd)
            for kb in cutlass.range_constexpr(nkb):
                cute.gemm(mma, acc, tCrA[None, None, kb, rd.index], tCrB[None, None, kb, rd.index], acc)
            cute.nvgpu.warpgroup.commit_group()
            rd.advance()
            for _ in cutlass.range(kt0 + 1, kt1, unroll=1):
                pipe.consumer_wait(rd)
                for kb in cutlass.range_constexpr(nkb):
                    cute.gemm(mma, acc, tCrA[None, None, kb, rd.index], tCrB[None, None, kb, rd.index], acc)
                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(1)
                pipe.consumer_release(rl)
                rl.advance()
                rd.advance()
            cute.nvgpu.warpgroup.wait_group(0)
            pipe.consumer_release(rl)
            cute.arch.barrier(barrier_id=1, number_of_threads=128 * self.wgs)
            if cutlass.const_expr(s == 1):
                lane = tidx % 32
                r0, c0 = tCcC[0]
                wrow = r0 // 64 * 64 + ((tc // 32) % 4) * 16 + ((lane // 8) % 2) * 8
                tok0 = c0 // (bn // self.wn) * (bn // self.wn)
                nj = bn // self.wn // 8
                for j in cutlass.range_constexpr(0, nj - 1, 2):
                    tok = tok0 + 8 * (j + lane // 16) + lane % 8
                    near_stsm(stg_u32 + cutlass.Uint32((tok * (bm + 8) + wrow) * 2),
                              [near_pack(acc[4 * j + 2 * q], acc[4 * j + 2 * q + 1]) for q in range(4)])
                if cutlass.const_expr(nj % 2 == 1):
                    tok = tok0 + 8 * (nj - 1) + lane % 8
                    near_stsm2(stg_u32 + cutlass.Uint32((tok * (bm + 8) + wrow) * 2),
                               [near_pack(acc[4 * (nj - 1) + 2 * q], acc[4 * (nj - 1) + 2 * q + 1]) for q in range(2)])
                cute.arch.barrier(barrier_id=1, number_of_threads=128 * self.wgs)
                chunks = bm // 8
                for it in cutlass.range(tc, nsub * bx * chunks, 128 * self.wgs, unroll=1):
                    t = it // chunks
                    c = it % chunks
                    base = row0 + (t // bx) * bx
                    tok = cutlass.min(base, m - bx) + t % bx
                    if tok >= base:
                        near_cp16(stg_u32 + cutlass.Uint32((t * (bm + 8) + c * 8) * 2),
                                  yp + (tok * n + bw * bm + c * 8))
            else:
                sacc = cute.make_tensor(cute.recast_ptr(stg, dtype=cutlass.Float32), cute.make_layout(bn * ldw))
                for i in cutlass.range_constexpr(cute.size(acc)):
                    r, c = tCcC[i]
                    sacc[c * ldw + r] = acc[i]
        if cutlass.const_expr(s > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if wg > 0:
                tc = tidx - 128
                t0 = ks * bn // s
                t1 = cutlass.min((ks + 1) * bn // s, nsub * bx)
                chunks = bm // 8
                for it in cutlass.range(tc, (t1 - t0) * chunks, 128 * self.wgs, unroll=1):
                    t = t0 + it // chunks
                    c = it % chunks
                    base = row0 + (t // bx) * bx
                    tok = cutlass.min(base, m - bx) + t % bx
                    if tok >= base:
                        off = cutlass.Uint32((t * ldw + c * 8) * 4)
                        v = list(near_ld8(near_mapa(stg_u32 + off, cutlass.Uint32(0)), True))
                        for j in cutlass.range_constexpr(1, s):
                            u = near_ld8(near_mapa(stg_u32 + off, cutlass.Uint32(j)), True)
                            for e in cutlass.range_constexpr(8):
                                v[e] = v[e] + u[e]
                        near_st8(yp + (tok * n + bw * bm + c * 8), v)
        if cutlass.const_expr(s > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()


near_FNS = {}


def near_compile(cfg):
    if cfg not in near_FNS:
        p, i = gen_ptr(None), cutlass.Int32(0)
        near_FNS[cfg] = cute.compile(near_Gemm(*cfg), p, p, p, i, i, i, make_fake_stream())
    return near_FNS[cfg]


def near_runner(weight, n, k, cfg):
    fn, w = near_compile(cfg), weight[:n]
    assert n % cfg[0] == 0 and k % 64 == 0

    def runner(x):
        assert x.shape[0] >= cfg[3]
        y = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
        fn(gen_ptr(w), gen_ptr(x), gen_ptr(y), x.shape[0], n, k, gen_stream(x))
        return y
    runner.keep = w
    return runner


def near_family(layer, m, fam):
    if fam == "F1":
        t = 2 if m <= 512 else 4 if m <= 1024 else 8
        fam = f"128t{t}s{2 if layer == 'pooler' and t == 2 else 1}"
    bm, rest = fam.split("t")
    t, rest = rest.split("s")
    s, _, wn = rest.partition("w")
    bm, t, s, wn = int(bm), int(t), int(s), int(wn or 1)
    g = 32 if t == 1 else 16 if bm == 192 else 8 * wn
    bn = min(-(-(-(-m // t)) // g) * g, (384 if bm == 128 and wn == 1 else 256 if bm < 192 else 192) * wn)
    bn = bn if bn <= 256 * wn else -(-bn // 16) * 16
    return (bm, bn, s, (bn if bn <= 256 else bn // 2) if t > 1 else 32, wn)


class gen_DynX:

    def __init__(self, op):
        self.op = op

    @cute.jit
    def __call__(self, w: cute.Tensor, xp: cute.Pointer, m: cutlass.Int32, y: cute.Tensor, stream: cuda.CUstream):
        self.op(w, cute.make_tensor(xp, cute.make_layout((m, self.op.k), stride=(self.op.k, 1))), y, stream)


def gen_o32_compile():
    return cute.compile(gen_DynX(o_m032_Resident(32, 8192, 1024)), gc_fake(cutlass.Uint8, (8192 * 1024 * 2,)),
                        gen_ptr(None), cutlass.Int32(0), gc_fake(cutlass.BFloat16, (32, 8192)), make_fake_stream())


def gen_o32_runner(weight):
    fn, cw = gen_o32_compile(), o_m032_pack(weight)
    w = from_dlpack(cw, assumed_align=16)

    def runner(x):
        y = torch.empty((32, 8192), dtype=torch.bfloat16, device=x.device)
        fn(w, gen_ptr(x), x.shape[0], from_dlpack(y, assumed_align=16), gen_stream(x))
        return y[:x.shape[0]]
    runner.keep = cw
    return runner


class gen_Sk2(sk2_Kernel):

    @cute.jit
    def __call__(self, ws: cute.Tensor, xp: cute.Pointer, m: cutlass.Int32, y: cute.Tensor, tab: cute.Tensor,
                 pmax: cutlass.Int32, base4: cutlass.Uint32, stream: cuda.CUstream):
        x3 = cute.make_tensor(xp, cute.make_layout((64, m, self.k // 64), stride=(1, self.k, 64)))
        sl = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
                                       cute.make_layout((64, 16, self.ups), stride=(1, 64, 1024)))
        atom, _ = gc_cpasync.make_tiled_tma_atom(gc_cpasync.CopyBulkTensorTileG2SOp(), x3, sl, (64, 16, self.ups))
        self.kernel(ws, atom, y, tab, pmax, base4).launch(grid=(self.n // self.r, 1, 1),
                                                          block=((self.nw + 1 + self.nesc) * 32, 1, 1),
                                                          smem=self.smem, stream=stream)


def gen_sk2_compile(graph, comp):
    n, k, nt, nwr, wsk, upw, nacc = sk2_GRAPHS[graph]
    return cute.compile(gen_Sk2(16, n, k, nt, nwr, wsk, upw, nacc, comp),
                        gc_fake(cutlass.Uint8, (n * k * (3 if comp else 4) // 2,)), gen_ptr(None), cutlass.Int32(0),
                        gc_fake(cutlass.BFloat16, (16, n)), gc_fake(cutlass.Int32, (n // (nwr * nt * 8) * sk2_CAP * 2,)),
                        cutlass.Int32(0), cutlass.Uint32(0), make_fake_stream())


def gen_sk2_runner(graph, weight):
    n, k, nt, nwr, wsk, upw, nacc = sk2_GRAPHS[graph]
    w, r = weight.contiguous(), nwr * nt * 8
    comp = sk2_compress(w)
    tab = torch.zeros(n // r * sk2_CAP * 2, dtype=torch.int32, device=w.device)
    pmax, base4 = 0, 0
    if comp is not None:
        t, pmax = sk2_table(*comp[2:], n, r)
        if pmax > sk2_CAP:
            comp, pmax = None, 0
        else:
            tab[:t.numel()] = t.view(-1)
            base4 = comp[1]
    units = comp[0] if comp is not None else sk2_tileunits(w).contiguous().view(torch.uint8).view(n // 8, k // 64, 1024)
    ws = sk2_stream(units, n, r, nt, nwr, wsk, upw)
    fn = gen_sk2_compile(graph, comp is not None)
    cws, ctab, pm, b4 = from_dlpack(ws, assumed_align=16), from_dlpack(tab, assumed_align=16), cutlass.Int32(pmax), cutlass.Uint32(base4)

    def runner(x):
        y = torch.empty((16, n), dtype=torch.bfloat16, device=x.device)
        fn(cws, gen_ptr(x), x.shape[0], from_dlpack(y, assumed_align=16), ctab, pm, b4, gen_stream(x))
        return y[:x.shape[0]]
    runner.keep = (ws, tab)
    return runner


class gen_Rz:

    def __init__(self, mb):
        self.op = router_rz_Gemm(mb, router_rz_CFG[mb])

    @cute.jit
    def __call__(self, w: cute.Tensor, xp: cute.Pointer, m: cutlass.Int32, y: cute.Tensor, tcnt: cute.Tensor,
                 stream: cuda.CUstream):
        self.op(w, cute.make_tensor(xp, cute.make_layout((m, 8192), stride=(8192, 1))), y, tcnt, stream)


def gen_rz_compile(mb):
    op = gen_Rz(mb)
    w, _, y, tcnt, s = router_rz_fakes(mb, op.op.tiles)
    return cute.compile(op, w, gen_ptr(None), cutlass.Int32(0), y, tcnt, s), op.op.tiles


def gen_rz_runner(wp, mb):
    fn, tiles = gen_rz_compile(mb)
    tc = torch.zeros(2 * tiles * 4, dtype=torch.int32, device=wp.device)
    cw, ct = from_dlpack(wp, assumed_align=16), from_dlpack(tc, assumed_align=16)

    def runner(x):
        m = x.shape[0]
        y = torch.empty((-(-m // mb) * mb, 256), dtype=torch.float32, device=x.device)
        for i in range(0, m, mb):
            fn(cw, gen_ptr(x[i:]), min(mb, m - i), from_dlpack(y[i:i + mb], assumed_align=16), ct, gen_stream(x))
        return y[:m]
    runner.keep = (wp, tc)
    return runner


route_NEAR = {
    ("qkv_gate", 2304): [(8, "oob", 8), (16, "oob", 16), (32, "oob", 32), (64, "near", "64t1s3"),
                         (192, "near", "64t1s3w2"), (448, "near", "64t3s1"), (1024, "near", "128t7s1"),
                         (1 << 62, "near", "192t11s1")],
    ("pooler", 4096): [(8, "oob", 8), (16, "oob", 16), (32, "oob", 32), (128, "near", "64t1s2"),
                       (192, "near", "64t1s2w2"), (256, "near", "64t1s2"), (304, "near", "128t2s2"),
                       (320, "near", "128t4s1"), (448, "near", "128t2s2"), (512, "near", "128t4s1"),
                       (1 << 62, "near", "F1")],
    ("unpooler", 8192): [(16, "sk2", 16), (32, "oob", 32), (64, "near", "64t1s1"), (104, "near", "128t2s1"),
                         (128, "oob", 128), (768, "near", "128t2s1"), (1 << 62, "near", "F1")],
    ("unpooler", 1024): [(7, "m", 8)],
    ("o", 8192): [(7, "m", 8), (16, "sk2", 16), (32, "o32", 32), (704, "near", "128t2s1"), (768, "gen", None),
                  (928, "near", "128t4s1"), (1 << 62, "gen", None)],
}
NEAR_TOP = 4096


def gen_ranges(layer, n):
    out, lo = [], 2
    for top, how, arg in route_NEAR[(layer, n)]:
        out.append((lo, top, how, arg))
        lo = top + 1
    return out if lo > 1 << 62 else out + [(lo, 1 << 62, "gen", None)]


def gen_near_cfgs(layer, lo, top, fam):
    return {near_family(layer, m, fam) for m in range(lo, min(top, NEAR_TOP) + 1)}


def gen_m_list():
    return [(layer, n, m) for (layer, n) in route_NEAR for lo, top, how, _ in gen_ranges(layer, n) if how == "m"
            for m in range(lo, top + 1)]


def gen_near(w, runs, clusters):
    near = {}
    for (layer, n) in route_NEAR:
        k = route_NK[layer][1]
        near[(layer, n)] = table = []
        gemm = None
        for lo, top, how, arg in gen_ranges(layer, n):
            r = runs.get((layer, n, arg))
            if how == "oob" and r is not None:
                table.append((top, lambda x, r=r: r(x)[:x.shape[0]]))
            elif how == "sk2":
                table.append((top, gen_sk2_runner(f"{layer}_m016", w[layer])))
            elif how == "o32":
                table.append((top, gen_o32_runner(w[layer])))
            elif how == "near":
                rs = {c: near_runner(w[layer], n, k, c) for c in gen_near_cfgs(layer, lo, top, arg)}
                table.append((top, lambda x, rs=rs, layer=layer, fam=arg: rs[near_family(layer, x.shape[0], fam)](x)))
            elif how == "gen":
                gemm = gemm or gen_gemm_runner(w[layer], n, k, clusters)
                table.append((top, gemm))
    for layer, n, m in gen_m_list():
        runs[(layer, n, m)] = route_BASE.get((layer, 8), route_SCORED[(layer, 8)])(w[layer], m=m, n=n, k=route_NK[layer][1])
    wp = router_rz_pack(w["router"]).view(-1).view(torch.uint8)
    near[("router", 256)] = [(mb, gen_rz_runner(wp, mb)) for mb in (32, 128)] + [(1 << 62, gen_rz_runner(wp, 256))]
    return near


def prepare(weights):
    w = {name: t.contiguous() for name, t in weights.items()}
    dev = w["qkv_gate"].device
    runs = {}
    with torch.cuda.device(dev):
        for (layer, m), build in route_SCORED.items():
            n = 1024 if layer == "unpooler" and m <= 8 else route_NK[layer][0]
            r = build(w[layer], m=m, n=n, k=route_NK[layer][1])
            if r is not None:
                runs[(layer, n, m)] = r
        base = dict(runs)
        for (layer, m), build in route_BASE.items():
            n = 1024 if layer == "unpooler" and m <= 8 else route_NK[layer][0]
            r = build(w[layer], m=m, n=n, k=route_NK[layer][1])
            if r is not None:
                base[(layer, n, m)] = r
        near = gen_near(w, base, torch.cuda.get_device_properties(dev).multi_processor_count // 2)
        for key, r in base.items():
            runs.setdefault(key, r)
        torch.cuda.synchronize()
    gc.collect()
    return {"runs": runs, "near": near}


def kernel_fn(data, state):
    x, c = data["x"], data["config"]
    layer, n, m = c["layer"], c["n"], x.shape[0]
    r = state["runs"].get((layer, n, m))
    if r is None:
        r = next(f for top, f in state["near"][(layer, n)] if m <= top)
    return r(x.contiguous())
