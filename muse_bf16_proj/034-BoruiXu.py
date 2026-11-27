# okc: problem=muse_bf16_proj
"""Dense projections for decode / verify shapes: every scored (layer, m) case runs its own kernel.

Own cases (19): one hand-specialized CUDA kernel per case, each in its own namespace with every parameter
hard-coded (source per case: dev/percase/cases/<layer>_m<m>.cu), all built as one extension. Junyi's cases
(11): per-case CuTe DSL kernels. Every other shape (tests only) runs cuBLAS through torch."""

# ===== BEGIN qkv_gate_m128 | sha256=6c4a55dd13bb511a010c2f157a396936a59967eb4e7098abbce22279f06fad2e =====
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

class qkv_gate_m128_FallbackGemm:

    def __init__(self, acc_dtype: type[cutlass.Numeric], tile_shape_mn: tuple[int, int], cluster_shape_mn: tuple[int, int]):
        self.acc_dtype = acc_dtype
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_inst_shape_mn = None
        self.tile_shape_mnk = (*tile_shape_mn, 1)
        self.atom_layout_mnk = (2, 1, 1) if self.tile_shape_mnk[0] > 64 and self.tile_shape_mnk[1] > 128 else (1, 1, 1)
        self.num_mcast_ctas_a = None
        self.num_mcast_ctas_b = None
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.tiled_mma = None
        self.occupancy = 1
        self.mma_warp_groups = math.prod(self.atom_layout_mnk)
        self.num_threads_per_warp_group = 128
        self.threads_per_cta = self.mma_warp_groups * self.num_threads_per_warp_group
        self.smem_capacity = utils.get_smem_capacity_in_bytes('sm_90')
        self.ab_stage = None
        self.epi_stage = None
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.epi_smem_layout_staged = None
        self.epi_tile = None
        self.shared_storage = None
        self.buffer_align_bytes = 1024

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
        self.epi_tile = sm90_utils.compute_tile_shape_or_override(self.tile_shape_mnk, self.c_dtype, is_cooperative=is_cooperative)
        self.ab_stage, self.epi_stage = self._compute_stages(self.tile_shape_mnk, self.a_dtype, self.b_dtype, self.smem_capacity, self.occupancy)
        self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged = self._make_smem_layouts(self.tile_shape_mnk, self.epi_tile, self.a_dtype, self.a_layout, self.b_dtype, self.b_layout, self.ab_stage, self.c_dtype, self.c_layout, self.epi_stage)

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, stream: cuda.CUstream):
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
            raise TypeError('a_dtype should be float16 or float8')
        self._setup_attributes()
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(a, self.a_smem_layout_staged, (self.tile_shape_mnk[0], self.tile_shape_mnk[2]), self.cluster_shape_mn[1])
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(b, self.b_smem_layout_staged, (self.tile_shape_mnk[1], self.tile_shape_mnk[2]), self.cluster_shape_mn[0])
        tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(c, self.epi_smem_layout_staged, self.epi_tile)
        grid = self._compute_grid(c, self.tile_shape_mnk, self.cluster_shape_mn)

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes]
        self.shared_storage = SharedStorage
        self.kernel(tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_c, tma_tensor_c, self.tiled_mma, self.cta_layout_mnk, self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged).launch(grid=grid, block=[self.threads_per_cta, 1, 1], cluster=(*self.cluster_shape_mn, 1), stream=stream)
        return

    @cute.kernel
    def kernel(self, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor, tma_atom_c: cute.CopyAtom, mC_mnl: cute.Tensor, tiled_mma: cute.TiledMma, cta_layout_mnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout, epi_smem_layout_staged: cute.ComposedLayout):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
        bidx, bidy, bidz = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        cidx, cidy, _ = cute.arch.cluster_idx()
        cdimx, cdimy, _ = cute.arch.cluster_dim()
        cluster_id = cidx + cdimx * cidy
        group_size_m = cutlass.min(8, cdimx)
        s_shape = ((group_size_m, cdimx // group_size_m), cdimy)
        s_stride = ((1, cdimy * group_size_m), group_size_m)
        s_layout = cute.make_layout(s_shape, stride=s_stride)
        num_reg_cids = cute.size(s_shape)
        cid_m, cid_n = s_layout.get_flat_coord(cluster_id % num_reg_cids)
        if cluster_id >= num_reg_cids:
            tail_size_m = cdimx % group_size_m
            tail_layout = cute.make_layout((tail_size_m, cdimy), stride=(1, tail_size_m))
            tail_cid = cluster_id - num_reg_cids
            tail_cid_m, tail_cid_n = tail_layout.get_flat_coord(tail_cid)
            cid_m = cute.size(s_shape, mode=[0]) + tail_cid_m
            cid_n = tail_cid_n
        bidx_in_cluster = cute.arch.block_in_cluster_idx()
        pid_m = cid_m * self.cluster_shape_mn[0] + bidx_in_cluster[0]
        pid_n = cid_n * self.cluster_shape_mn[1] + bidx_in_cluster[1]
        tile_coord_mnkl = (pid_m, pid_n, None, bidz)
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
        num_warps = self.threads_per_cta // 32
        consumer_arrive_cnt = mcast_size * num_warps
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_arrive_cnt)
        cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(barrier_storage=mainloop_pipeline_array_ptr, num_stages=self.ab_stage, producer_group=mainloop_pipeline_producer_group, consumer_group=mainloop_pipeline_consumer_group, tx_count=tma_copy_bytes, cta_layout_vmnk=cta_layout_vmnk, defer_sync=True)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sC_ptr = cute.recast_ptr(sA.iterator, epi_smem_layout_staged.inner, dtype=self.c_dtype)
        sC = cute.make_tensor(sC_ptr, epi_smem_layout_staged.outer)
        gA_mkl = cute.local_tile(mA_mkl, self.tile_shape_mnk, tile_coord_mnkl, proj=(1, None, 1))
        gB_nkl = cute.local_tile(mB_nkl, self.tile_shape_mnk, tile_coord_mnkl, proj=(None, 1, 1))
        gC_mnl = cute.local_tile(mC_mnl, self.tile_shape_mnk, tile_coord_mnkl, proj=(1, 1, None))
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        warp_group_thread_layout = cute.make_layout(self.mma_warp_groups, stride=self.num_threads_per_warp_group)
        thr_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx))
        tCgC = thr_mma.partition_C(gC_mnl)
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        a_cta_crd = cluster_coord_mnk[1]
        sA_for_tma_partition = cute.group_modes(sA, 0, 2)
        gA_for_tma_partition = cute.group_modes(gA_mkl, 0, 2)
        tAsA, tAgA_mkl = cute.nvgpu.cpasync.tma_partition(tma_atom_a, a_cta_crd, a_cta_layout, sA_for_tma_partition, gA_for_tma_partition)
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        sB_for_tma_partition = cute.group_modes(sB, 0, 2)
        gB_for_tma_partition = cute.group_modes(gB_nkl, 0, 2)
        tBsB, tBgB_nkl = cute.nvgpu.cpasync.tma_partition(tma_atom_b, b_cta_crd, b_cta_layout, sB_for_tma_partition, gB_for_tma_partition)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        acc_shape = tCgC.shape
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        k_tile_cnt = cute.size(gA_mkl, mode=[2])
        prefetch_k_tile_cnt = cutlass.max(cutlass.min(self.ab_stage, k_tile_cnt), 0)
        mainloop_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
        if warp_idx == 0:
            for prefetch_idx in cutlass.range(prefetch_k_tile_cnt, unroll=1):
                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                mainloop_pipeline.producer_commit(mainloop_producer_state)
                mainloop_producer_state.advance()
        k_pipe_mmas = 1
        mainloop_consumer_read_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
        mainloop_consumer_release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
        peek_ab_full_status = cutlass.Boolean(1)
        if mainloop_consumer_read_state.count < k_tile_cnt:
            peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
        num_k_blocks = cute.size(tCrA, mode=[2])
        for k_tile in cutlass.range_constexpr(k_pipe_mmas):
            mainloop_pipeline.consumer_wait(mainloop_consumer_read_state, peek_ab_full_status)
            cute.nvgpu.warpgroup.fence()
            for k_block_idx in cutlass.range(num_k_blocks, unroll_full=True):
                k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                tCrA_1phase = tCrA[k_block_coord]
                tCrB_1phase = tCrB[k_block_coord]
                cute.gemm(tiled_mma, accumulators, tCrA_1phase, tCrB_1phase, accumulators)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.commit_group()
            mainloop_consumer_read_state.advance()
            peek_ab_full_status = cutlass.Boolean(1)
            if mainloop_consumer_read_state.count < k_tile_cnt:
                peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
        for k_tile in cutlass.range(k_pipe_mmas, k_tile_cnt, 1, unroll=1):
            mainloop_pipeline.consumer_wait(mainloop_consumer_read_state, peek_ab_full_status)
            cute.nvgpu.warpgroup.fence()
            for k_block_idx in cutlass.range(num_k_blocks, unroll_full=True):
                k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                tCrA_1phase = tCrA[k_block_coord]
                tCrB_1phase = tCrB[k_block_coord]
                cute.gemm(tiled_mma, accumulators, tCrA_1phase, tCrB_1phase, accumulators)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)
            mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
            mainloop_consumer_read_state.advance()
            mainloop_consumer_release_state.advance()
            peek_ab_full_status = cutlass.Boolean(1)
            if mainloop_consumer_read_state.count < k_tile_cnt:
                peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
            if warp_idx == 0 and mainloop_producer_state.count < k_tile_cnt:
                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                mainloop_pipeline.producer_commit(mainloop_producer_state)
                mainloop_producer_state.advance()
        cute.nvgpu.warpgroup.wait_group(0)
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            cute.arch.sync_threads()
        copy_atom_r2s = sm90_utils.sm90_get_smem_store_op(self.c_layout, elem_ty_d=self.c_dtype, elem_ty_acc=self.acc_dtype)
        copy_atom_C = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 4), self.c_dtype)
        tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
        tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sD = thr_copy_r2s.partition_D(sC)
        tRS_rAcc = tiled_copy_r2s.retile(accumulators)
        rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
        tRS_rD_layout = cute.make_layout(rD_shape[:3])
        tRS_rD = cute.make_rmem_tensor_like(tRS_rD_layout, self.acc_dtype)
        size_tRS_rD = cute.size(tRS_rD)
        sepi_for_tma_partition = cute.group_modes(sC, 0, 2)
        tCgC_for_tma_partition = cute.zipped_divide(gC_mnl, self.epi_tile)
        bSG_sD, bSG_gD = cute.nvgpu.cpasync.tma_partition(tma_atom_c, 0, cute.make_layout(1), sepi_for_tma_partition, tCgC_for_tma_partition)
        epi_tile_num = cute.size(tCgC_for_tma_partition, mode=[1])
        epi_tile_shape = tCgC_for_tma_partition.shape[1]
        epi_tile_layout = cute.make_layout(epi_tile_shape, stride=(epi_tile_shape[1], 1))
        c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_cta)
        c_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.epi_stage, producer_group=c_producer_group)
        for epi_idx in cutlass.range_constexpr(epi_tile_num):
            for epi_v in cutlass.range_constexpr(size_tRS_rD):
                tRS_rD[epi_v] = tRS_rAcc[epi_idx * size_tRS_rD + epi_v]
            tRS_rD_out = cute.make_rmem_tensor_like(tRS_rD_layout, self.c_dtype)
            acc_vec = tRS_rD.load()
            tRS_rD_out.store(acc_vec.to(self.c_dtype))
            epi_buffer = epi_idx % cute.size(tRS_sD, mode=[3])
            cute.copy(tiled_copy_r2s, tRS_rD_out, tRS_sD[None, None, None, epi_buffer])
            cute.arch.fence_proxy('async.shared', space='cta')
            pipeline.sync(barrier_id=1)
            gmem_coord = epi_tile_layout.get_hier_coord(epi_idx)
            if warp_idx == 0:
                cute.copy(tma_atom_c, bSG_sD[None, epi_buffer], bSG_gD[None, gmem_coord])
                c_pipeline.producer_commit()
                c_pipeline.producer_acquire()
            pipeline.sync(barrier_id=1)
        if warp_idx == 0:
            c_pipeline.producer_tail()
        return

    @staticmethod
    def _compute_stages(tile_shape_mnk: tuple[int, int, int], a_dtype: type[cutlass.Numeric], b_dtype: type[cutlass.Numeric], smem_capacity: int, occupancy: int) -> tuple[int, int]:
        epi_stage = 4
        epi_bytes = 0
        a_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        b_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        ab_bytes_per_stage = cute.size(a_shape) * a_dtype.width // 8 + cute.size(b_shape) * b_dtype.width // 8
        mbar_helpers_bytes = 1024
        ab_stage = (smem_capacity // occupancy - mbar_helpers_bytes - epi_bytes) // ab_bytes_per_stage
        return (ab_stage, epi_stage)

    @staticmethod
    def _make_smem_layouts(tile_shape_mnk: tuple[int, int, int], epi_tile: tuple[int, int], a_dtype: type[cutlass.Numeric], a_layout: utils.LayoutEnum, b_dtype: type[cutlass.Numeric], b_layout: utils.LayoutEnum, ab_stage: int, c_dtype: type[cutlass.Numeric], c_layout: utils.LayoutEnum, epi_stage: int) -> tuple[cute.ComposedLayout, cute.ComposedLayout, cute.ComposedLayout]:
        a_smem_layout_staged = sm90_utils.make_smem_layout_a(a_layout, tile_shape_mnk, a_dtype, ab_stage)
        b_smem_layout_staged = sm90_utils.make_smem_layout_b(b_layout, tile_shape_mnk, b_dtype, ab_stage)
        epi_smem_layout_staged = sm90_utils.make_smem_layout_epi(c_dtype, c_layout, epi_tile, epi_stage)
        return (a_smem_layout_staged, b_smem_layout_staged, epi_smem_layout_staged)

    @staticmethod
    def _compute_grid(c: cute.Tensor, tile_shape_mnk: tuple[int, int, int], cluster_shape_mn: tuple[int, int]) -> tuple[int, int, int]:
        c_shape = (tile_shape_mnk[0], tile_shape_mnk[1])
        gc = cute.zipped_divide(c, tiler=c_shape)
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        clusters = cute.ceil_div(cute.get(gc.layout, mode=[1]).shape, cluster_shape_mnl)
        grid = tuple((x * y for x, y in zip(clusters, cluster_shape_mnl)))
        return grid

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
        valid_ab_dtypes = {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.Uint8, cutlass.Int8}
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
        acc_ab_compatibility = {cutlass.Float32: {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Uint8, cutlass.Int8}}
        if a_dtype not in acc_ab_compatibility[acc_dtype]:
            is_valid = False
        acc_c_compatibility = {cutlass.Float32: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Int32, cutlass.Int8, cutlass.Uint8}}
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

def qkv_gate_m128_build_fallback(weight, m=None, n=None, k=None):
    m = 128 if m is None else int(m)
    n = (1024 if 'qkv_gate' == 'unpooler' and m <= 8 else 2304) if n is None else int(n)
    k = 8192 if k is None else int(k)
    if m < 1 or n < 1 or n > weight.shape[0] or (k != weight.shape[1]):
        raise ValueError('invalid projection dimensions')
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise TypeError('this projection requires CUDA BF16 weights')
    if n % 8 or k % 8:
        raise ValueError('TMA contiguous dimensions must be aligned to 16 bytes')
    prepared_weight = weight[:n].contiguous()
    weight_3d = prepared_weight.unsqueeze(0).permute(1, 2, 0)
    cute_weight = from_dlpack(weight_3d, assumed_align=16)
    synthetic_x = torch.zeros((1, m, k), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    synthetic_out = torch.empty((1, m, n), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    cute_x = from_dlpack(synthetic_x, assumed_align=16)
    cute_out = from_dlpack(synthetic_out, assumed_align=16)
    gemm = qkv_gate_m128_FallbackGemm(cutlass.Float32, (64, 64), (1, 1))
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    compiled = cute.compile(gemm, cute_x, cute_weight, cute_out, stream)
    compiled(cute_x, cute_weight, cute_out, stream)

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared_weight.device:
            raise ValueError('input does not match this prepared projection')
        x_3d = x.contiguous().unsqueeze(0).permute(1, 2, 0)
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        compiled(from_dlpack(x_3d, assumed_align=16), cute_weight, from_dlpack(out.unsqueeze(0).permute(1, 2, 0), assumed_align=16), stream)
        return out
    return runner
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
        return qkv_gate_m128_build_fallback(weight, m=m, n=n, k=k)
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
# ===== END qkv_gate_m128 =====

# ===== BEGIN o_m001 | sha256=27c5cea859ea0957ffd896b2a0f52b56585e303f40b25baefe05a7cac7b0f006 =====
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack

class o_m001_VectorGemv:

    def __init__(self, m, n, k):
        self.m, self.n, self.k = (m, n, k)

    @cute.jit
    def __call__(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        self.kernel(w, x, y).launch(grid=(cute.ceil_div(self.n, 32), self.m, 1), block=(512, 1, 1), min_blocks_per_mp=2, preferred_smem_carveout=0, stream=stream)

    @cute.kernel
    def kernel(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        block, token, _ = cute.arch.block_idx()
        token = 0 if cutlass.const_expr(self.m == 1) else token
        row = block * 32 + tid // 16
        lane = tid % 16
        wr = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
        xr = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
        acc = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)
        acc.fill(0.0)
        for chunk in cutlass.range_constexpr(self.k // 128):
            kk = chunk * 128 + lane * 8
            if row < self.n:
                ptr = w.iterator + cute.assume((chunk * self.n + row) * 128 + lane * 8, divby=8)
                cute.autovec_copy(cute.make_tensor(ptr, cute.make_layout(8)), wr)
            else:
                wr.fill(0)
            ptr = x.iterator + cute.assume(token * self.k + kk, divby=8)
            cute.autovec_copy(cute.make_tensor(ptr, cute.make_layout(8)), xr)
            for j in cutlass.range_constexpr(8):
                acc[j] = cute.math.fma(wr[j].to(cutlass.Float32), xr[j].to(cutlass.Float32), acc[j])
        value = cutlass.Float32(0.0)
        for j in cutlass.range_constexpr(8):
            value += acc[j]
        for shift in cutlass.range_constexpr(4):
            value += cute.arch.shuffle_sync_down(value, 8 >> shift, mask_and_clamp=4111)
        if lane == 0 and (cutlass.const_expr(self.n % 32 == 0) or row < self.n):
            y[token, row] = value.to(cutlass.BFloat16)

def build_o_m001(weight, m=None, n=None, k=None):
    m = 1 if m is None else int(m)
    n = 8192 if n is None else int(n)
    k = 1024 if k is None else int(k)
    if m < 1 or n < 1 or n > weight.shape[0] or (k < 128) or (k > weight.shape[1]) or k % 128:
        raise ValueError('invalid O shape; K must be a multiple of 128')
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError('O weights must be CUDA BF16')
    prepared = weight[:n, :k].contiguous().view(n, k // 128, 128).transpose(0, 1).contiguous()
    cw = from_dlpack(prepared.view(-1), assumed_align=16)
    op = o_m001_VectorGemv(m, n, k)
    sx = torch.empty((m, k), dtype=torch.bfloat16, device=weight.device)
    sy = torch.empty((m, n), dtype=torch.bfloat16, device=weight.device)
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    compiled = cute.compile(op, cw, from_dlpack(sx, assumed_align=16), from_dlpack(sy, assumed_align=16), stream)

    def runner(x):
        if x.shape != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared.device:
            raise ValueError('O input does not match prepared shape/dtype/device')
        contiguous = x.contiguous()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        compiled(cw, from_dlpack(contiguous, assumed_align=16), from_dlpack(out, assumed_align=16), cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return out
    return runner
# ===== END o_m001 =====

# ===== BEGIN o_m008 | sha256=f91c5debe7fb85cd22881aa99d32f80553128ec23202742b88b610c3f6012daa =====
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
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

def build_o_m008(weight, m=None, n=None, k=None):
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
# ===== END o_m008 =====

# ===== BEGIN o_m128 | sha256=acf243d9c93c0b832edccaac8d89d981d26de902ca223547f7ccfa3e5b16629a =====
import math
from typing import Optional, Tuple, Type
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.runtime import from_dlpack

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
# ===== END o_m128 =====

# ===== BEGIN o_m256 | sha256=7464ff10e3cd4347000db3d32f9fed59f1bc32079c32bff06e94dd45513c98b0 =====
import math
from typing import Optional, Tuple, Type
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.runtime import from_dlpack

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
# ===== END o_m256 =====

# ===== BEGIN pooler_m128 | sha256=f8dd4eb8078394dac39756b55dfc7b7ba445e6ba78f95bfba5d2b564faf39eb0 =====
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

class pooler_m128_FallbackGemm:

    def __init__(self, acc_dtype: type[cutlass.Numeric], tile_shape_mn: tuple[int, int], cluster_shape_mn: tuple[int, int]):
        self.acc_dtype = acc_dtype
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_inst_shape_mn = None
        self.tile_shape_mnk = (*tile_shape_mn, 1)
        self.atom_layout_mnk = (2, 1, 1) if self.tile_shape_mnk[0] > 64 and self.tile_shape_mnk[1] > 128 else (1, 1, 1)
        self.num_mcast_ctas_a = None
        self.num_mcast_ctas_b = None
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.tiled_mma = None
        self.occupancy = 1
        self.mma_warp_groups = math.prod(self.atom_layout_mnk)
        self.num_threads_per_warp_group = 128
        self.threads_per_cta = self.mma_warp_groups * self.num_threads_per_warp_group
        self.smem_capacity = utils.get_smem_capacity_in_bytes('sm_90')
        self.ab_stage = None
        self.epi_stage = None
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.epi_smem_layout_staged = None
        self.epi_tile = None
        self.shared_storage = None
        self.buffer_align_bytes = 1024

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
        self.epi_tile = sm90_utils.compute_tile_shape_or_override(self.tile_shape_mnk, self.c_dtype, is_cooperative=is_cooperative)
        self.ab_stage, self.epi_stage = self._compute_stages(self.tile_shape_mnk, self.a_dtype, self.b_dtype, self.smem_capacity, self.occupancy)
        self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged = self._make_smem_layouts(self.tile_shape_mnk, self.epi_tile, self.a_dtype, self.a_layout, self.b_dtype, self.b_layout, self.ab_stage, self.c_dtype, self.c_layout, self.epi_stage)

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, stream: cuda.CUstream):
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
            raise TypeError('a_dtype should be float16 or float8')
        self._setup_attributes()
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(a, self.a_smem_layout_staged, (self.tile_shape_mnk[0], self.tile_shape_mnk[2]), self.cluster_shape_mn[1])
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(b, self.b_smem_layout_staged, (self.tile_shape_mnk[1], self.tile_shape_mnk[2]), self.cluster_shape_mn[0])
        tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(c, self.epi_smem_layout_staged, self.epi_tile)
        grid = self._compute_grid(c, self.tile_shape_mnk, self.cluster_shape_mn)

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes]
        self.shared_storage = SharedStorage
        self.kernel(tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_c, tma_tensor_c, self.tiled_mma, self.cta_layout_mnk, self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged).launch(grid=grid, block=[self.threads_per_cta, 1, 1], cluster=(*self.cluster_shape_mn, 1), stream=stream)
        return

    @cute.kernel
    def kernel(self, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor, tma_atom_c: cute.CopyAtom, mC_mnl: cute.Tensor, tiled_mma: cute.TiledMma, cta_layout_mnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout, epi_smem_layout_staged: cute.ComposedLayout):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
        bidx, bidy, bidz = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        cidx, cidy, _ = cute.arch.cluster_idx()
        cdimx, cdimy, _ = cute.arch.cluster_dim()
        cluster_id = cidx + cdimx * cidy
        group_size_m = cutlass.min(8, cdimx)
        s_shape = ((group_size_m, cdimx // group_size_m), cdimy)
        s_stride = ((1, cdimy * group_size_m), group_size_m)
        s_layout = cute.make_layout(s_shape, stride=s_stride)
        num_reg_cids = cute.size(s_shape)
        cid_m, cid_n = s_layout.get_flat_coord(cluster_id % num_reg_cids)
        if cluster_id >= num_reg_cids:
            tail_size_m = cdimx % group_size_m
            tail_layout = cute.make_layout((tail_size_m, cdimy), stride=(1, tail_size_m))
            tail_cid = cluster_id - num_reg_cids
            tail_cid_m, tail_cid_n = tail_layout.get_flat_coord(tail_cid)
            cid_m = cute.size(s_shape, mode=[0]) + tail_cid_m
            cid_n = tail_cid_n
        bidx_in_cluster = cute.arch.block_in_cluster_idx()
        pid_m = cid_m * self.cluster_shape_mn[0] + bidx_in_cluster[0]
        pid_n = cid_n * self.cluster_shape_mn[1] + bidx_in_cluster[1]
        tile_coord_mnkl = (pid_m, pid_n, None, bidz)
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
        num_warps = self.threads_per_cta // 32
        consumer_arrive_cnt = mcast_size * num_warps
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_arrive_cnt)
        cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(barrier_storage=mainloop_pipeline_array_ptr, num_stages=self.ab_stage, producer_group=mainloop_pipeline_producer_group, consumer_group=mainloop_pipeline_consumer_group, tx_count=tma_copy_bytes, cta_layout_vmnk=cta_layout_vmnk, defer_sync=True)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sC_ptr = cute.recast_ptr(sA.iterator, epi_smem_layout_staged.inner, dtype=self.c_dtype)
        sC = cute.make_tensor(sC_ptr, epi_smem_layout_staged.outer)
        gA_mkl = cute.local_tile(mA_mkl, self.tile_shape_mnk, tile_coord_mnkl, proj=(1, None, 1))
        gB_nkl = cute.local_tile(mB_nkl, self.tile_shape_mnk, tile_coord_mnkl, proj=(None, 1, 1))
        gC_mnl = cute.local_tile(mC_mnl, self.tile_shape_mnk, tile_coord_mnkl, proj=(1, 1, None))
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        warp_group_thread_layout = cute.make_layout(self.mma_warp_groups, stride=self.num_threads_per_warp_group)
        thr_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx))
        tCgC = thr_mma.partition_C(gC_mnl)
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        a_cta_crd = cluster_coord_mnk[1]
        sA_for_tma_partition = cute.group_modes(sA, 0, 2)
        gA_for_tma_partition = cute.group_modes(gA_mkl, 0, 2)
        tAsA, tAgA_mkl = cute.nvgpu.cpasync.tma_partition(tma_atom_a, a_cta_crd, a_cta_layout, sA_for_tma_partition, gA_for_tma_partition)
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        sB_for_tma_partition = cute.group_modes(sB, 0, 2)
        gB_for_tma_partition = cute.group_modes(gB_nkl, 0, 2)
        tBsB, tBgB_nkl = cute.nvgpu.cpasync.tma_partition(tma_atom_b, b_cta_crd, b_cta_layout, sB_for_tma_partition, gB_for_tma_partition)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        acc_shape = tCgC.shape
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        k_tile_cnt = cute.size(gA_mkl, mode=[2])
        prefetch_k_tile_cnt = cutlass.max(cutlass.min(self.ab_stage, k_tile_cnt), 0)
        mainloop_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
        if warp_idx == 0:
            for prefetch_idx in cutlass.range(prefetch_k_tile_cnt, unroll=1):
                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                mainloop_pipeline.producer_commit(mainloop_producer_state)
                mainloop_producer_state.advance()
        k_pipe_mmas = 1
        mainloop_consumer_read_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
        mainloop_consumer_release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
        peek_ab_full_status = cutlass.Boolean(1)
        if mainloop_consumer_read_state.count < k_tile_cnt:
            peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
        num_k_blocks = cute.size(tCrA, mode=[2])
        for k_tile in cutlass.range_constexpr(k_pipe_mmas):
            mainloop_pipeline.consumer_wait(mainloop_consumer_read_state, peek_ab_full_status)
            cute.nvgpu.warpgroup.fence()
            for k_block_idx in cutlass.range(num_k_blocks, unroll_full=True):
                k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                tCrA_1phase = tCrA[k_block_coord]
                tCrB_1phase = tCrB[k_block_coord]
                cute.gemm(tiled_mma, accumulators, tCrA_1phase, tCrB_1phase, accumulators)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.commit_group()
            mainloop_consumer_read_state.advance()
            peek_ab_full_status = cutlass.Boolean(1)
            if mainloop_consumer_read_state.count < k_tile_cnt:
                peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
        for k_tile in cutlass.range(k_pipe_mmas, k_tile_cnt, 1, unroll=1):
            mainloop_pipeline.consumer_wait(mainloop_consumer_read_state, peek_ab_full_status)
            cute.nvgpu.warpgroup.fence()
            for k_block_idx in cutlass.range(num_k_blocks, unroll_full=True):
                k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                tCrA_1phase = tCrA[k_block_coord]
                tCrB_1phase = tCrB[k_block_coord]
                cute.gemm(tiled_mma, accumulators, tCrA_1phase, tCrB_1phase, accumulators)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)
            mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
            mainloop_consumer_read_state.advance()
            mainloop_consumer_release_state.advance()
            peek_ab_full_status = cutlass.Boolean(1)
            if mainloop_consumer_read_state.count < k_tile_cnt:
                peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
            if warp_idx == 0 and mainloop_producer_state.count < k_tile_cnt:
                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                mainloop_pipeline.producer_commit(mainloop_producer_state)
                mainloop_producer_state.advance()
        cute.nvgpu.warpgroup.wait_group(0)
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            cute.arch.sync_threads()
        copy_atom_r2s = sm90_utils.sm90_get_smem_store_op(self.c_layout, elem_ty_d=self.c_dtype, elem_ty_acc=self.acc_dtype)
        copy_atom_C = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 4), self.c_dtype)
        tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
        tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sD = thr_copy_r2s.partition_D(sC)
        tRS_rAcc = tiled_copy_r2s.retile(accumulators)
        rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
        tRS_rD_layout = cute.make_layout(rD_shape[:3])
        tRS_rD = cute.make_rmem_tensor_like(tRS_rD_layout, self.acc_dtype)
        size_tRS_rD = cute.size(tRS_rD)
        sepi_for_tma_partition = cute.group_modes(sC, 0, 2)
        tCgC_for_tma_partition = cute.zipped_divide(gC_mnl, self.epi_tile)
        bSG_sD, bSG_gD = cute.nvgpu.cpasync.tma_partition(tma_atom_c, 0, cute.make_layout(1), sepi_for_tma_partition, tCgC_for_tma_partition)
        epi_tile_num = cute.size(tCgC_for_tma_partition, mode=[1])
        epi_tile_shape = tCgC_for_tma_partition.shape[1]
        epi_tile_layout = cute.make_layout(epi_tile_shape, stride=(epi_tile_shape[1], 1))
        c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_cta)
        c_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.epi_stage, producer_group=c_producer_group)
        for epi_idx in cutlass.range_constexpr(epi_tile_num):
            for epi_v in cutlass.range_constexpr(size_tRS_rD):
                tRS_rD[epi_v] = tRS_rAcc[epi_idx * size_tRS_rD + epi_v]
            tRS_rD_out = cute.make_rmem_tensor_like(tRS_rD_layout, self.c_dtype)
            acc_vec = tRS_rD.load()
            tRS_rD_out.store(acc_vec.to(self.c_dtype))
            epi_buffer = epi_idx % cute.size(tRS_sD, mode=[3])
            cute.copy(tiled_copy_r2s, tRS_rD_out, tRS_sD[None, None, None, epi_buffer])
            cute.arch.fence_proxy('async.shared', space='cta')
            pipeline.sync(barrier_id=1)
            gmem_coord = epi_tile_layout.get_hier_coord(epi_idx)
            if warp_idx == 0:
                cute.copy(tma_atom_c, bSG_sD[None, epi_buffer], bSG_gD[None, gmem_coord])
                c_pipeline.producer_commit()
                c_pipeline.producer_acquire()
            pipeline.sync(barrier_id=1)
        if warp_idx == 0:
            c_pipeline.producer_tail()
        return

    @staticmethod
    def _compute_stages(tile_shape_mnk: tuple[int, int, int], a_dtype: type[cutlass.Numeric], b_dtype: type[cutlass.Numeric], smem_capacity: int, occupancy: int) -> tuple[int, int]:
        epi_stage = 4
        epi_bytes = 0
        a_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        b_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        ab_bytes_per_stage = cute.size(a_shape) * a_dtype.width // 8 + cute.size(b_shape) * b_dtype.width // 8
        mbar_helpers_bytes = 1024
        ab_stage = (smem_capacity // occupancy - mbar_helpers_bytes - epi_bytes) // ab_bytes_per_stage
        return (ab_stage, epi_stage)

    @staticmethod
    def _make_smem_layouts(tile_shape_mnk: tuple[int, int, int], epi_tile: tuple[int, int], a_dtype: type[cutlass.Numeric], a_layout: utils.LayoutEnum, b_dtype: type[cutlass.Numeric], b_layout: utils.LayoutEnum, ab_stage: int, c_dtype: type[cutlass.Numeric], c_layout: utils.LayoutEnum, epi_stage: int) -> tuple[cute.ComposedLayout, cute.ComposedLayout, cute.ComposedLayout]:
        a_smem_layout_staged = sm90_utils.make_smem_layout_a(a_layout, tile_shape_mnk, a_dtype, ab_stage)
        b_smem_layout_staged = sm90_utils.make_smem_layout_b(b_layout, tile_shape_mnk, b_dtype, ab_stage)
        epi_smem_layout_staged = sm90_utils.make_smem_layout_epi(c_dtype, c_layout, epi_tile, epi_stage)
        return (a_smem_layout_staged, b_smem_layout_staged, epi_smem_layout_staged)

    @staticmethod
    def _compute_grid(c: cute.Tensor, tile_shape_mnk: tuple[int, int, int], cluster_shape_mn: tuple[int, int]) -> tuple[int, int, int]:
        c_shape = (tile_shape_mnk[0], tile_shape_mnk[1])
        gc = cute.zipped_divide(c, tiler=c_shape)
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        clusters = cute.ceil_div(cute.get(gc.layout, mode=[1]).shape, cluster_shape_mnl)
        grid = tuple((x * y for x, y in zip(clusters, cluster_shape_mnl)))
        return grid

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
        valid_ab_dtypes = {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.Uint8, cutlass.Int8}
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
        acc_ab_compatibility = {cutlass.Float32: {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Uint8, cutlass.Int8}}
        if a_dtype not in acc_ab_compatibility[acc_dtype]:
            is_valid = False
        acc_c_compatibility = {cutlass.Float32: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Int32, cutlass.Int8, cutlass.Uint8}}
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

def pooler_m128_build_fallback(weight, m=None, n=None, k=None):
    m = 128 if m is None else int(m)
    n = (1024 if 'pooler' == 'unpooler' and m <= 8 else 4096) if n is None else int(n)
    k = 8192 if k is None else int(k)
    if m < 1 or n < 1 or n > weight.shape[0] or (k != weight.shape[1]):
        raise ValueError('invalid projection dimensions')
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise TypeError('this projection requires CUDA BF16 weights')
    if n % 8 or k % 8:
        raise ValueError('TMA contiguous dimensions must be aligned to 16 bytes')
    prepared_weight = weight[:n].contiguous()
    weight_3d = prepared_weight.unsqueeze(0).permute(1, 2, 0)
    cute_weight = from_dlpack(weight_3d, assumed_align=16)
    synthetic_x = torch.zeros((1, m, k), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    synthetic_out = torch.empty((1, m, n), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    cute_x = from_dlpack(synthetic_x, assumed_align=16)
    cute_out = from_dlpack(synthetic_out, assumed_align=16)
    gemm = pooler_m128_FallbackGemm(cutlass.Float32, (64, 64), (1, 1))
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    compiled = cute.compile(gemm, cute_x, cute_weight, cute_out, stream)
    compiled(cute_x, cute_weight, cute_out, stream)

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared_weight.device:
            raise ValueError('input does not match this prepared projection')
        x_3d = x.contiguous().unsqueeze(0).permute(1, 2, 0)
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        compiled(from_dlpack(x_3d, assumed_align=16), cute_weight, from_dlpack(out.unsqueeze(0).permute(1, 2, 0), assumed_align=16), stream)
        return out
    return runner
'CPU template; pooler_m128 is replaced separately in each independently editable case.'
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.base_dsl import dsl_user_op as pooler_m128_dsl_user_op
from cutlass._mlir import ir as pooler_m128_ir
from cutlass._mlir.dialects import llvm as pooler_m128_llvm

@pooler_m128_dsl_user_op
def pooler_m128_load4(ptr, stream=False, *, loc=None, ip=None):
    op = 'ld.global.nc.L1::no_allocate.L2::256B.v4.u32' if stream else 'ld.global.nc.v4.u32'
    result = pooler_m128_llvm.inline_asm(pooler_m128_ir.Type.parse('!llvm.struct<(i32, i32, i32, i32)>'), [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)], op + ' {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', has_side_effects=True, loc=loc, ip=ip)
    return tuple((cutlass.Uint32(pooler_m128_llvm.extractvalue(cutlass.Uint32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4)))

@pooler_m128_dsl_user_op
def pooler_m128_mma(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    args = [v.ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)]
    result = pooler_m128_llvm.inline_asm(pooler_m128_ir.Type.parse('!llvm.struct<(f32, f32, f32, f32)>'), args, 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};', '=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f', has_side_effects=True, loc=loc, ip=ip)
    return tuple((cutlass.Float32(pooler_m128_llvm.extractvalue(cutlass.Float32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4)))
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

def build_pooler_m128(weight, m=None, n=None, k=None):
    m = 128 if m is None else int(m)
    n = 4096 if n is None else int(n)
    k = 8192 if k is None else int(k)
    if (m, n, k) != (128, 4096, 8192):
        return pooler_m128_build_fallback(weight, m=m, n=n, k=k)
    if weight.dtype != torch.bfloat16 or not weight.is_cuda or tuple(weight.shape) != (n, k):
        raise ValueError('BKP2 requires the BF16 pooler matrix')
    packed, offsets = pooler_m128_bkp_encode(weight)
    if packed.numel() > 0.85 * weight.numel() * 2:
        return pooler_m128_build_fallback(weight, m=m, n=n, k=k)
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
# ===== END pooler_m128 =====

# ===== BEGIN pooler_m256 | sha256=9e7c32cde4523cf2dc8d48155f15af0ed2ccb5061ec21451ccdc4cfb99f5d02a =====
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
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

class pooler_m256_FallbackGemm:

    def __init__(self, acc_dtype: type[cutlass.Numeric], tile_shape_mn: tuple[int, int], cluster_shape_mn: tuple[int, int]):
        self.acc_dtype = acc_dtype
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_inst_shape_mn = None
        self.tile_shape_mnk = (*tile_shape_mn, 1)
        self.atom_layout_mnk = (2, 1, 1) if self.tile_shape_mnk[0] > 64 and self.tile_shape_mnk[1] > 128 else (1, 1, 1)
        self.num_mcast_ctas_a = None
        self.num_mcast_ctas_b = None
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.tiled_mma = None
        self.occupancy = 1
        self.mma_warp_groups = math.prod(self.atom_layout_mnk)
        self.num_threads_per_warp_group = 128
        self.threads_per_cta = self.mma_warp_groups * self.num_threads_per_warp_group
        self.smem_capacity = utils.get_smem_capacity_in_bytes('sm_90')
        self.ab_stage = None
        self.epi_stage = None
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.epi_smem_layout_staged = None
        self.epi_tile = None
        self.shared_storage = None
        self.buffer_align_bytes = 1024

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
        self.epi_tile = sm90_utils.compute_tile_shape_or_override(self.tile_shape_mnk, self.c_dtype, is_cooperative=is_cooperative)
        self.ab_stage, self.epi_stage = self._compute_stages(self.tile_shape_mnk, self.a_dtype, self.b_dtype, self.smem_capacity, self.occupancy)
        self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged = self._make_smem_layouts(self.tile_shape_mnk, self.epi_tile, self.a_dtype, self.a_layout, self.b_dtype, self.b_layout, self.ab_stage, self.c_dtype, self.c_layout, self.epi_stage)

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, stream: cuda.CUstream):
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
            raise TypeError('a_dtype should be float16 or float8')
        self._setup_attributes()
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(a, self.a_smem_layout_staged, (self.tile_shape_mnk[0], self.tile_shape_mnk[2]), self.cluster_shape_mn[1])
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(b, self.b_smem_layout_staged, (self.tile_shape_mnk[1], self.tile_shape_mnk[2]), self.cluster_shape_mn[0])
        tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(c, self.epi_smem_layout_staged, self.epi_tile)
        grid = self._compute_grid(c, self.tile_shape_mnk, self.cluster_shape_mn)

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes]
        self.shared_storage = SharedStorage
        self.kernel(tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_c, tma_tensor_c, self.tiled_mma, self.cta_layout_mnk, self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged).launch(grid=grid, block=[self.threads_per_cta, 1, 1], cluster=(*self.cluster_shape_mn, 1), stream=stream)
        return

    @cute.kernel
    def kernel(self, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor, tma_atom_c: cute.CopyAtom, mC_mnl: cute.Tensor, tiled_mma: cute.TiledMma, cta_layout_mnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout, epi_smem_layout_staged: cute.ComposedLayout):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
        bidx, bidy, bidz = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        cidx, cidy, _ = cute.arch.cluster_idx()
        cdimx, cdimy, _ = cute.arch.cluster_dim()
        cluster_id = cidx + cdimx * cidy
        group_size_m = cutlass.min(8, cdimx)
        s_shape = ((group_size_m, cdimx // group_size_m), cdimy)
        s_stride = ((1, cdimy * group_size_m), group_size_m)
        s_layout = cute.make_layout(s_shape, stride=s_stride)
        num_reg_cids = cute.size(s_shape)
        cid_m, cid_n = s_layout.get_flat_coord(cluster_id % num_reg_cids)
        if cluster_id >= num_reg_cids:
            tail_size_m = cdimx % group_size_m
            tail_layout = cute.make_layout((tail_size_m, cdimy), stride=(1, tail_size_m))
            tail_cid = cluster_id - num_reg_cids
            tail_cid_m, tail_cid_n = tail_layout.get_flat_coord(tail_cid)
            cid_m = cute.size(s_shape, mode=[0]) + tail_cid_m
            cid_n = tail_cid_n
        bidx_in_cluster = cute.arch.block_in_cluster_idx()
        pid_m = cid_m * self.cluster_shape_mn[0] + bidx_in_cluster[0]
        pid_n = cid_n * self.cluster_shape_mn[1] + bidx_in_cluster[1]
        tile_coord_mnkl = (pid_m, pid_n, None, bidz)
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
        num_warps = self.threads_per_cta // 32
        consumer_arrive_cnt = mcast_size * num_warps
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_arrive_cnt)
        cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(barrier_storage=mainloop_pipeline_array_ptr, num_stages=self.ab_stage, producer_group=mainloop_pipeline_producer_group, consumer_group=mainloop_pipeline_consumer_group, tx_count=tma_copy_bytes, cta_layout_vmnk=cta_layout_vmnk, defer_sync=True)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sC_ptr = cute.recast_ptr(sA.iterator, epi_smem_layout_staged.inner, dtype=self.c_dtype)
        sC = cute.make_tensor(sC_ptr, epi_smem_layout_staged.outer)
        gA_mkl = cute.local_tile(mA_mkl, self.tile_shape_mnk, tile_coord_mnkl, proj=(1, None, 1))
        gB_nkl = cute.local_tile(mB_nkl, self.tile_shape_mnk, tile_coord_mnkl, proj=(None, 1, 1))
        gC_mnl = cute.local_tile(mC_mnl, self.tile_shape_mnk, tile_coord_mnkl, proj=(1, 1, None))
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        warp_group_thread_layout = cute.make_layout(self.mma_warp_groups, stride=self.num_threads_per_warp_group)
        thr_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx))
        tCgC = thr_mma.partition_C(gC_mnl)
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        a_cta_crd = cluster_coord_mnk[1]
        sA_for_tma_partition = cute.group_modes(sA, 0, 2)
        gA_for_tma_partition = cute.group_modes(gA_mkl, 0, 2)
        tAsA, tAgA_mkl = cute.nvgpu.cpasync.tma_partition(tma_atom_a, a_cta_crd, a_cta_layout, sA_for_tma_partition, gA_for_tma_partition)
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        sB_for_tma_partition = cute.group_modes(sB, 0, 2)
        gB_for_tma_partition = cute.group_modes(gB_nkl, 0, 2)
        tBsB, tBgB_nkl = cute.nvgpu.cpasync.tma_partition(tma_atom_b, b_cta_crd, b_cta_layout, sB_for_tma_partition, gB_for_tma_partition)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        acc_shape = tCgC.shape
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        k_tile_cnt = cute.size(gA_mkl, mode=[2])
        prefetch_k_tile_cnt = cutlass.max(cutlass.min(self.ab_stage, k_tile_cnt), 0)
        mainloop_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
        if warp_idx == 0:
            for prefetch_idx in cutlass.range(prefetch_k_tile_cnt, unroll=1):
                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                mainloop_pipeline.producer_commit(mainloop_producer_state)
                mainloop_producer_state.advance()
        k_pipe_mmas = 1
        mainloop_consumer_read_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
        mainloop_consumer_release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
        peek_ab_full_status = cutlass.Boolean(1)
        if mainloop_consumer_read_state.count < k_tile_cnt:
            peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
        num_k_blocks = cute.size(tCrA, mode=[2])
        for k_tile in cutlass.range_constexpr(k_pipe_mmas):
            mainloop_pipeline.consumer_wait(mainloop_consumer_read_state, peek_ab_full_status)
            cute.nvgpu.warpgroup.fence()
            for k_block_idx in cutlass.range(num_k_blocks, unroll_full=True):
                k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                tCrA_1phase = tCrA[k_block_coord]
                tCrB_1phase = tCrB[k_block_coord]
                cute.gemm(tiled_mma, accumulators, tCrA_1phase, tCrB_1phase, accumulators)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.commit_group()
            mainloop_consumer_read_state.advance()
            peek_ab_full_status = cutlass.Boolean(1)
            if mainloop_consumer_read_state.count < k_tile_cnt:
                peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
        for k_tile in cutlass.range(k_pipe_mmas, k_tile_cnt, 1, unroll=1):
            mainloop_pipeline.consumer_wait(mainloop_consumer_read_state, peek_ab_full_status)
            cute.nvgpu.warpgroup.fence()
            for k_block_idx in cutlass.range(num_k_blocks, unroll_full=True):
                k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                tCrA_1phase = tCrA[k_block_coord]
                tCrB_1phase = tCrB[k_block_coord]
                cute.gemm(tiled_mma, accumulators, tCrA_1phase, tCrB_1phase, accumulators)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)
            mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
            mainloop_consumer_read_state.advance()
            mainloop_consumer_release_state.advance()
            peek_ab_full_status = cutlass.Boolean(1)
            if mainloop_consumer_read_state.count < k_tile_cnt:
                peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
            if warp_idx == 0 and mainloop_producer_state.count < k_tile_cnt:
                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                mainloop_pipeline.producer_commit(mainloop_producer_state)
                mainloop_producer_state.advance()
        cute.nvgpu.warpgroup.wait_group(0)
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            cute.arch.sync_threads()
        copy_atom_r2s = sm90_utils.sm90_get_smem_store_op(self.c_layout, elem_ty_d=self.c_dtype, elem_ty_acc=self.acc_dtype)
        copy_atom_C = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 4), self.c_dtype)
        tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
        tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sD = thr_copy_r2s.partition_D(sC)
        tRS_rAcc = tiled_copy_r2s.retile(accumulators)
        rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
        tRS_rD_layout = cute.make_layout(rD_shape[:3])
        tRS_rD = cute.make_rmem_tensor_like(tRS_rD_layout, self.acc_dtype)
        size_tRS_rD = cute.size(tRS_rD)
        sepi_for_tma_partition = cute.group_modes(sC, 0, 2)
        tCgC_for_tma_partition = cute.zipped_divide(gC_mnl, self.epi_tile)
        bSG_sD, bSG_gD = cute.nvgpu.cpasync.tma_partition(tma_atom_c, 0, cute.make_layout(1), sepi_for_tma_partition, tCgC_for_tma_partition)
        epi_tile_num = cute.size(tCgC_for_tma_partition, mode=[1])
        epi_tile_shape = tCgC_for_tma_partition.shape[1]
        epi_tile_layout = cute.make_layout(epi_tile_shape, stride=(epi_tile_shape[1], 1))
        c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_cta)
        c_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.epi_stage, producer_group=c_producer_group)
        for epi_idx in cutlass.range_constexpr(epi_tile_num):
            for epi_v in cutlass.range_constexpr(size_tRS_rD):
                tRS_rD[epi_v] = tRS_rAcc[epi_idx * size_tRS_rD + epi_v]
            tRS_rD_out = cute.make_rmem_tensor_like(tRS_rD_layout, self.c_dtype)
            acc_vec = tRS_rD.load()
            tRS_rD_out.store(acc_vec.to(self.c_dtype))
            epi_buffer = epi_idx % cute.size(tRS_sD, mode=[3])
            cute.copy(tiled_copy_r2s, tRS_rD_out, tRS_sD[None, None, None, epi_buffer])
            cute.arch.fence_proxy('async.shared', space='cta')
            pipeline.sync(barrier_id=1)
            gmem_coord = epi_tile_layout.get_hier_coord(epi_idx)
            if warp_idx == 0:
                cute.copy(tma_atom_c, bSG_sD[None, epi_buffer], bSG_gD[None, gmem_coord])
                c_pipeline.producer_commit()
                c_pipeline.producer_acquire()
            pipeline.sync(barrier_id=1)
        if warp_idx == 0:
            c_pipeline.producer_tail()
        return

    @staticmethod
    def _compute_stages(tile_shape_mnk: tuple[int, int, int], a_dtype: type[cutlass.Numeric], b_dtype: type[cutlass.Numeric], smem_capacity: int, occupancy: int) -> tuple[int, int]:
        epi_stage = 4
        epi_bytes = 0
        a_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        b_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        ab_bytes_per_stage = cute.size(a_shape) * a_dtype.width // 8 + cute.size(b_shape) * b_dtype.width // 8
        mbar_helpers_bytes = 1024
        ab_stage = (smem_capacity // occupancy - mbar_helpers_bytes - epi_bytes) // ab_bytes_per_stage
        return (ab_stage, epi_stage)

    @staticmethod
    def _make_smem_layouts(tile_shape_mnk: tuple[int, int, int], epi_tile: tuple[int, int], a_dtype: type[cutlass.Numeric], a_layout: utils.LayoutEnum, b_dtype: type[cutlass.Numeric], b_layout: utils.LayoutEnum, ab_stage: int, c_dtype: type[cutlass.Numeric], c_layout: utils.LayoutEnum, epi_stage: int) -> tuple[cute.ComposedLayout, cute.ComposedLayout, cute.ComposedLayout]:
        a_smem_layout_staged = sm90_utils.make_smem_layout_a(a_layout, tile_shape_mnk, a_dtype, ab_stage)
        b_smem_layout_staged = sm90_utils.make_smem_layout_b(b_layout, tile_shape_mnk, b_dtype, ab_stage)
        epi_smem_layout_staged = sm90_utils.make_smem_layout_epi(c_dtype, c_layout, epi_tile, epi_stage)
        return (a_smem_layout_staged, b_smem_layout_staged, epi_smem_layout_staged)

    @staticmethod
    def _compute_grid(c: cute.Tensor, tile_shape_mnk: tuple[int, int, int], cluster_shape_mn: tuple[int, int]) -> tuple[int, int, int]:
        c_shape = (tile_shape_mnk[0], tile_shape_mnk[1])
        gc = cute.zipped_divide(c, tiler=c_shape)
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        clusters = cute.ceil_div(cute.get(gc.layout, mode=[1]).shape, cluster_shape_mnl)
        grid = tuple((x * y for x, y in zip(clusters, cluster_shape_mnl)))
        return grid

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
        valid_ab_dtypes = {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.Uint8, cutlass.Int8}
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
        acc_ab_compatibility = {cutlass.Float32: {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Uint8, cutlass.Int8}}
        if a_dtype not in acc_ab_compatibility[acc_dtype]:
            is_valid = False
        acc_c_compatibility = {cutlass.Float32: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Int32, cutlass.Int8, cutlass.Uint8}}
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

def pooler_m256_build_fallback(weight, m=None, n=None, k=None):
    m = 256 if m is None else int(m)
    n = (1024 if 'pooler' == 'unpooler' and m <= 8 else 4096) if n is None else int(n)
    k = 8192 if k is None else int(k)
    if m < 1 or n < 1 or n > weight.shape[0] or (k != weight.shape[1]):
        raise ValueError('invalid projection dimensions')
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise TypeError('this projection requires CUDA BF16 weights')
    if n % 8 or k % 8:
        raise ValueError('TMA contiguous dimensions must be aligned to 16 bytes')
    prepared_weight = weight[:n].contiguous()
    weight_3d = prepared_weight.unsqueeze(0).permute(1, 2, 0)
    cute_weight = from_dlpack(weight_3d, assumed_align=16)
    synthetic_x = torch.zeros((1, m, k), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    synthetic_out = torch.empty((1, m, n), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    cute_x = from_dlpack(synthetic_x, assumed_align=16)
    cute_out = from_dlpack(synthetic_out, assumed_align=16)
    gemm = pooler_m256_FallbackGemm(cutlass.Float32, (64, 64), (1, 1))
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    compiled = cute.compile(gemm, cute_x, cute_weight, cute_out, stream)
    compiled(cute_x, cute_weight, cute_out, stream)

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared_weight.device:
            raise ValueError('input does not match this prepared projection')
        x_3d = x.contiguous().unsqueeze(0).permute(1, 2, 0)
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        compiled(from_dlpack(x_3d, assumed_align=16), cute_weight, from_dlpack(out.unsqueeze(0).permute(1, 2, 0), assumed_align=16), stream)
        return out
    return runner
from typing import Optional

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
        return pooler_m256_build_fallback(weight, m=m, n=n, k=k)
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
# ===== END pooler_m256 =====

# ===== BEGIN unpooler_m001 | sha256=723f6056daab3d298c0b60ef33f7f83d1dcc98ac8bb6f35f3c08197963db82b0 =====
import math
from typing import Tuple, Type
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack, make_fake_stream

class unpooler_m001_gemm:
    _FP16_BF16_DTYPES = (cutlass.Float16, cutlass.BFloat16)
    _FP8_DTYPES = (cutlass.Float8E4M3FN, cutlass.Float8E5M2)
    _MMA_SHAPE_FP16_BF16 = (16, 8, 16)
    _MMA_SHAPE_FP8 = (16, 8, 32)
    _CTA_TILER_FP16_BF16 = (16, 16, 32)
    _CTA_TILER_FP8 = (128, 128, 64)

    def __init__(self, ab_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], acc_dtype: Type[cutlass.Numeric], atom_layout_mnk: Tuple[int, int, int], is_m_major_c: bool=False):
        self.ab_dtype = ab_dtype
        self.c_dtype = c_dtype
        self.acc_dtype = acc_dtype
        self.is_fp8 = self.ab_dtype in self._FP8_DTYPES
        assert self.ab_dtype in self._FP16_BF16_DTYPES + self._FP8_DTYPES, 'ab_dtype must be one of Float16, BFloat16, Float8E4M3FN, Float8E5M2'
        self.cta_tiler = self._CTA_TILER_FP8 if self.is_fp8 else self._CTA_TILER_FP16_BF16
        self.num_stages = 4
        self.atom_layout_mnk = atom_layout_mnk
        atom_lay_M, atom_lay_N, atom_lay_K = self.atom_layout_mnk
        self.num_threads = atom_lay_M * atom_lay_N * atom_lay_K * 32
        self.bM, self.bN, self.bK = self.cta_tiler
        self.mma_inst_shape = self._MMA_SHAPE_FP8 if self.is_fp8 else self._MMA_SHAPE_FP16_BF16
        mmaM, mmaN, mmaK = self.mma_inst_shape
        if is_m_major_c:
            assert self.bM % (atom_lay_N * mmaM) == 0, 'bM must be divisible by MMA instruction'
            assert self.bN % (atom_lay_M * mmaN) == 0, 'bN must be divisible by MMA instruction'
        else:
            assert self.bM % (atom_lay_M * mmaM) == 0, 'bM must be divisible by MMA instruction'
            assert self.bN % (atom_lay_N * mmaN) == 0, 'bN must be divisible by MMA instruction'
        assert atom_lay_K == 1, 'this example does not support atom layout K > 1'
        assert self.bK % mmaK == 0, 'bK must be divisible by MMA instruction'
        assert self.num_stages >= 3, 'num_stages must be greater than or equal to 3'

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, stream: cuda.CUstream, epilogue_op: cutlass.Constexpr=lambda x: x):
        atom_layout_mnk = self.atom_layout_mnk
        self.a_major_mode = utils.LayoutEnum.from_tensor(mA)
        self.b_major_mode = utils.LayoutEnum.from_tensor(mB)
        self.c_major_mode = utils.LayoutEnum.from_tensor(mC)
        ab_copy_bits = 128
        sA_layout, sA_swizzle = self._make_smem_layout_AB(mA.element_type, self.a_major_mode, ab_copy_bits, (self.cta_tiler[0], self.cta_tiler[2], self.num_stages))
        sB_layout, sB_swizzle = self._make_smem_layout_AB(mB.element_type, self.b_major_mode, ab_copy_bits, (self.cta_tiler[1], self.cta_tiler[2], self.num_stages))
        sC_layout = self._make_smem_layout_C(mC.element_type, self.c_major_mode, ab_copy_bits, (self.cta_tiler[0], self.cta_tiler[1]))
        atom_async_copy = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL), mA.element_type, num_bits_per_copy=ab_copy_bits)
        tiled_copy_A = self._make_gmem_tiled_copy_AB(atom_async_copy, mA.element_type, self.a_major_mode, ab_copy_bits)
        tiled_copy_B = self._make_gmem_tiled_copy_AB(atom_async_copy, mB.element_type, self.b_major_mode, ab_copy_bits)
        c_copy_bits = 128
        atom_sync_copy = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mC.element_type, num_bits_per_copy=c_copy_bits)
        tiled_copy_C = self._make_gmem_tiled_copy_C(atom_sync_copy, mC.element_type, self.c_major_mode, c_copy_bits)
        if cutlass.const_expr(self.is_fp8):
            op = cute.nvgpu.warp.MmaFP8Op(self.ab_dtype, self.acc_dtype, self.mma_inst_shape)
        else:
            op = cute.nvgpu.warp.MmaF16BF16Op(self.ab_dtype, self.acc_dtype, self.mma_inst_shape)
        permutation_mnk = (atom_layout_mnk[0] * self.mma_inst_shape[0], atom_layout_mnk[1] * self.mma_inst_shape[1] * 2, atom_layout_mnk[2] * self.mma_inst_shape[2])
        tC = cute.make_layout(atom_layout_mnk)
        tiled_mma = cute.make_tiled_mma(op, tC, permutation_mnk=permutation_mnk)
        grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN, 1))
        raster_factor = 1
        grid_dim_n = cute.size(grid_dim[1])
        if grid_dim_n > 5:
            raster_factor = 8
        elif grid_dim_n > 2:
            raster_factor = 4
        elif grid_dim_n > 1:
            raster_factor = 2
        rasterization_remap_grid_dim = (cute.size(grid_dim[0]) * raster_factor, (cute.size(grid_dim[1]) + raster_factor - 1) // raster_factor, cute.size(grid_dim[2]))
        self.kernel(mA, mB, mC, sA_layout, sA_swizzle, sB_layout, sB_swizzle, sC_layout, tiled_copy_A, tiled_copy_B, tiled_copy_C, tiled_mma, raster_factor, epilogue_op).launch(grid=rasterization_remap_grid_dim, block=[self.num_threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, sA_layout: cute.Layout, sA_swizzle: cute.Swizzle, sB_layout: cute.Layout, sB_swizzle: cute.Swizzle, sC_layout: cute.ComposedLayout, tiled_copy_A: cute.TiledCopy, tiled_copy_B: cute.TiledCopy, tiled_copy_C: cute.TiledCopy, tiled_mma: cute.TiledMma, rasterization_factor: cutlass.Int32, epilogue_op: cutlass.Constexpr=lambda x: x):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN, 1))
        offset_tile_x, offset_tile_y = self.raster_tile(bidx, bidy, rasterization_factor)
        if grid_dim[0] <= offset_tile_x or grid_dim[1] <= offset_tile_y:
            pass
        else:
            tiler_coord = (offset_tile_x, offset_tile_y, None)
            gA = cute.local_tile(mA[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(1, None, 1))
            gB = cute.local_tile(mB[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(None, 1, 1))
            gC = cute.local_tile(mC[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(1, 1, None))
            residual_k = cute.size(mA, mode=[1]) - cutlass.Int32(self.bK) * cute.size(gA, mode=[2])
            gA = cute.domain_offset((0, residual_k, 0), gA)
            gB = cute.domain_offset((0, residual_k, 0), gB)
            gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
            gB = cute.make_tensor(gB.iterator.align(16), gB.layout)
            mcA = cute.make_identity_tensor(mA.layout.shape)
            mcB = cute.make_identity_tensor(mB.layout.shape)
            cA = cute.local_tile(mcA[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(1, None, 1))
            cB = cute.local_tile(mcB[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(None, 1, 1))
            cA = cute.domain_offset((0, residual_k, 0), cA)
            cB = cute.domain_offset((0, residual_k, 0), cB)

            @cute.struct
            class SharedStorageAB:
                a: cute.struct.Align[cute.struct.MemRange[mA.element_type, cute.cosize(sA_layout)], 16]
                b: cute.struct.Align[cute.struct.MemRange[mB.element_type, cute.cosize(sB_layout)], 16]

            @cute.struct
            class SharedStorageC:
                c: cute.struct.Align[cute.struct.MemRange[mC.element_type, cute.cosize(sC_layout)], 16]
            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(max(SharedStorageAB.size_in_bytes(), SharedStorageC.size_in_bytes()), byte_alignment=16)
            sA = SharedStorageAB(storage).a.get_tensor(sA_layout, swizzle=sA_swizzle)
            sB = SharedStorageAB(storage).b.get_tensor(sB_layout, swizzle=sB_swizzle)
            sC = SharedStorageC(storage).c.get_tensor(sC_layout)
            thr_copy_A = tiled_copy_A.get_slice(tidx)
            thr_copy_B = tiled_copy_B.get_slice(tidx)
            thr_copy_C = tiled_copy_C.get_slice(tidx)
            tAgA = thr_copy_A.partition_S(gA)
            tAsA = thr_copy_A.partition_D(sA)
            tBgB = thr_copy_B.partition_S(gB)
            tBsB = thr_copy_B.partition_D(sB)
            tCsC_epilogue = thr_copy_C.partition_S(sC)
            tCgC_epilogue = thr_copy_C.partition_D(gC)
            tAcA = thr_copy_A.partition_S(cA)
            tBcB = thr_copy_B.partition_S(cB)
            tApA = cute.make_rmem_tensor(cute.make_layout((tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])), stride=(cute.size(tAgA, mode=[1]), 1, 0)), cutlass.Boolean)
            tBpB = cute.make_rmem_tensor(cute.make_layout((tBsB.shape[0][1], cute.size(tBsB, mode=[1]), cute.size(tBsB, mode=[2])), stride=(cute.size(tBsB, mode=[1]), 1, 0)), cutlass.Boolean)
            for rest_v in range(tApA.shape[0]):
                for m in range(tApA.shape[1]):
                    tApA[rest_v, m, 0] = cute.elem_less(tAcA[(0, rest_v), m, 0, 0][0], mA.shape[0])
            for rest_v in range(tBpB.shape[0]):
                for n in range(tBpB.shape[1]):
                    tBpB[rest_v, n, 0] = cute.elem_less(tBcB[(0, rest_v), n, 0, 0][0], mB.shape[0])
            tAsA.fill(0)
            tBsB.fill(0)
            cute.arch.sync_threads()
            num_smem_stages = cute.size(tAsA, mode=[3])
            k_tile_count = cute.size(tAgA, mode=[3])
            k_tile_index = cutlass.Int32(0)
            for k in range(tApA.shape[2]):
                if cute.elem_less(cutlass.Int32(-1), tAcA[0, 0, k, 0][1]):
                    cute.copy(tiled_copy_A, tAgA[None, None, k, k_tile_index], tAsA[None, None, k, 0], pred=tApA[None, None, k])
            for k in range(tBpB.shape[2]):
                if cute.elem_less(cutlass.Int32(-1), tBcB[0, 0, k, 0][1]):
                    cute.copy(tiled_copy_B, tBgB[None, None, k, k_tile_index], tBsB[None, None, k, 0], pred=tBpB[None, None, k])
            k_tile_index = k_tile_index + 1
            cute.arch.cp_async_commit_group()
            for k_tile in range(1, num_smem_stages - 1):
                if k_tile == k_tile_count:
                    tApA.fill(0)
                    tBpB.fill(0)
                cute.copy(tiled_copy_A, tAgA[None, None, None, k_tile_index], tAsA[None, None, None, k_tile], pred=tApA)
                cute.copy(tiled_copy_B, tBgB[None, None, None, k_tile_index], tBsB[None, None, None, k_tile], pred=tBpB)
                k_tile_index = k_tile_index + 1
                cute.arch.cp_async_commit_group()
            thr_mma = tiled_mma.get_slice(tidx)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCsC = thr_mma.partition_C(sC)
            tCgC = thr_mma.partition_C(gC)
            tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            tCrC = tiled_mma.make_fragment_C(tCgC)
            tCrC.fill(0.0)
            if cutlass.const_expr(self.is_fp8):
                if cutlass.const_expr(self.a_major_mode == utils.LayoutEnum.ROW_MAJOR):
                    atom_copy_s2r_A = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x16x8bOp(False, 4), mA.element_type)
                else:
                    atom_copy_s2r_A = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mA.element_type, num_bits_per_copy=8)
                if cutlass.const_expr(self.b_major_mode == utils.LayoutEnum.ROW_MAJOR):
                    atom_copy_s2r_B = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x16x8bOp(False, 4), mB.element_type)
                else:
                    atom_copy_s2r_B = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mB.element_type, num_bits_per_copy=8)
            else:
                atom_copy_s2r_A = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(self.a_major_mode != utils.LayoutEnum.ROW_MAJOR, 4), mA.element_type)
                atom_copy_s2r_B = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_major_mode != utils.LayoutEnum.ROW_MAJOR, 4), mB.element_type)
            tiled_copy_s2r_A = cute.make_tiled_copy_A(atom_copy_s2r_A, tiled_mma)
            tiled_copy_s2r_B = cute.make_tiled_copy_B(atom_copy_s2r_B, tiled_mma)
            thr_copy_ldmatrix_A = tiled_copy_s2r_A.get_slice(tidx)
            thr_copy_ldmatrix_B = tiled_copy_s2r_B.get_slice(tidx)
            tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)
            tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)
            tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB)
            tCrB_copy_view = thr_copy_ldmatrix_B.retile(tCrB)
            smem_pipe_read = 0
            smem_pipe_write = num_smem_stages - 1
            tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
            tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]
            num_k_block = cute.size(tCrA, mode=[2])
            if num_k_block > 1:
                cute.arch.cp_async_wait_group(num_smem_stages - 2)
                cute.arch.sync_threads()
                cute.copy(tiled_copy_s2r_A, tCsA_p[None, None, 0], tCrA_copy_view[None, None, 0])
                cute.copy(tiled_copy_s2r_B, tCsB_p[None, None, 0], tCrB_copy_view[None, None, 0])
            for k_tile in range(k_tile_count):
                for k_block in cutlass.range(num_k_block, unroll_full=True):
                    if k_block == num_k_block - 1:
                        tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
                        tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]
                        cute.arch.cp_async_wait_group(num_smem_stages - 2)
                        cute.arch.sync_threads()
                    k_block_next = (k_block + 1) % num_k_block
                    cute.copy(tiled_copy_s2r_A, tCsA_p[None, None, k_block_next], tCrA_copy_view[None, None, k_block_next])
                    cute.copy(tiled_copy_s2r_B, tCsB_p[None, None, k_block_next], tCrB_copy_view[None, None, k_block_next])
                    if k_block == 0:
                        if k_tile + num_smem_stages - 1 < k_tile_count:
                            cute.copy(tiled_copy_A, tAgA[None, None, None, k_tile_index], tAsA[None, None, None, smem_pipe_write], pred=tApA)
                        if k_tile + num_smem_stages - 1 < k_tile_count:
                            cute.copy(tiled_copy_B, tBgB[None, None, None, k_tile_index], tBsB[None, None, None, smem_pipe_write], pred=tBpB)
                        k_tile_index = k_tile_index + 1
                        cute.arch.cp_async_commit_group()
                        smem_pipe_write = smem_pipe_read
                        smem_pipe_read = smem_pipe_read + 1
                        if smem_pipe_read == num_smem_stages:
                            smem_pipe_read = 0
                    cute.gemm(tiled_mma, tCrC, tCrA[None, None, k_block], tCrB[None, None, k_block], tCrC)
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            tCrD = cute.make_fragment_like(tCrC, self.c_dtype)
            tCrD[None] = epilogue_op(tCrC.load()).to(self.c_dtype)
            cute.autovec_copy(tCrD, tCsC)
            ceilM, ceilN, _ = cute.ceil_div(mC.shape, (self.bM, self.bN, 1))
            mcC = cute.make_identity_tensor((cute.size(ceilM) * self.cta_tiler[0], cute.size(ceilN) * self.cta_tiler[1], 1))
            cC = cute.local_tile(mcC[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(1, 1, None))
            tCcC = thr_copy_C.partition_S(cC)
            tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
            cute.arch.sync_threads()
            cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)
            tCpC = cute.make_rmem_tensor(cute.make_layout((tCgC_epilogue.shape[0][1], cute.size(tCgC_epilogue, mode=[1]), cute.size(tCgC_epilogue, mode=[2])), stride=(cute.size(tCgC_epilogue, mode=[1]), 1, 0)), cutlass.Boolean)
            for rest_v in range(tCpC.shape[0]):
                for m in range(tCpC.shape[1]):
                    tCpC[rest_v, m, 0] = cute.elem_less(tCcC[(0, rest_v), m, 0][0], mC.shape[0])
            for rest_v in range(tCpC.shape[0]):
                for n in range(tCpC.shape[2]):
                    if cute.elem_less(tCcC[(0, rest_v), 0, n][1], mC.shape[1]):
                        cute.copy(tiled_copy_C, tCrC_epilogue[None, None, n], tCgC_epilogue[None, None, n], pred=tCpC[None, None, n])
        return

    def _make_smem_layout_AB(self, dtype, major_mode, copy_bits, smem_tiler):
        major_mode_size = smem_tiler[1] if major_mode == utils.LayoutEnum.ROW_MAJOR else smem_tiler[0]
        max_elems = 128 * 8 // dtype.width
        major_mode_size = min(major_mode_size, max_elems)
        swizzle_bits = int(math.log2(major_mode_size * dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)
        base_bits = int(math.log2(copy_bits // 8))
        shift_bits = int(math.log2(copy_bits // dtype.width))
        swizzle = cute.make_swizzle(swizzle_bits, base_bits, shift_bits)
        layout_atom_outer = cute.make_layout((8, major_mode_size), stride=(major_mode_size, 1)) if major_mode == utils.LayoutEnum.ROW_MAJOR else cute.make_layout((major_mode_size, 8), stride=(1, major_mode_size))
        layout = cute.tile_to_shape(layout_atom_outer, smem_tiler, (0, 1, 2))
        return (layout, swizzle)

    def _make_smem_layout_C(self, dtype, major_mode, copy_bits, smem_tiler):
        major_mode_size = smem_tiler[1] if major_mode == utils.LayoutEnum.ROW_MAJOR else smem_tiler[0]
        swizzle_bits = int(math.log2(major_mode_size * dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)
        layout_atom_outer = cute.make_layout((8, major_mode_size), stride=(major_mode_size, 1)) if major_mode == utils.LayoutEnum.ROW_MAJOR else cute.make_layout((major_mode_size, 8), stride=(1, major_mode_size))
        layout_atom = cute.make_composed_layout(cute.make_swizzle(swizzle_bits, 3, 4), 0, layout_atom_outer)
        if major_mode == utils.LayoutEnum.COL_MAJOR:
            layout_atom = cute.make_composed_layout(cute.make_swizzle(0, 3, 4), 0, layout_atom_outer)
        layout = cute.tile_to_shape(layout_atom, smem_tiler, (0, 1))
        return layout

    def _make_gmem_tiled_copy_AB(self, atom_copy, dtype, major_mode, copy_bits):
        copy_elems = copy_bits // dtype.width
        shape_dim_1 = cute.size(self.bK) // copy_elems
        thread_layout = cute.make_layout((self.num_threads // shape_dim_1, shape_dim_1), stride=(shape_dim_1, 1))
        if major_mode != utils.LayoutEnum.ROW_MAJOR:
            shape_dim_0 = cute.size(self.bM) // copy_elems
            thread_layout = cute.make_layout((shape_dim_0, self.num_threads // shape_dim_0), stride=(1, shape_dim_0))
        value_layout = cute.make_layout((1, copy_elems)) if major_mode == utils.LayoutEnum.ROW_MAJOR else cute.make_layout((copy_elems, 1))
        return cute.make_tiled_copy_tv(atom_copy, thread_layout, value_layout)

    def _make_gmem_tiled_copy_C(self, atom_copy, dtype, major_mode, copy_bits):
        copy_elems = copy_bits // dtype.width
        shape_dim_1 = cute.size(self.bN) // copy_elems
        thread_layout = cute.make_layout((self.num_threads // shape_dim_1, shape_dim_1), stride=(shape_dim_1, 1))
        if major_mode != utils.LayoutEnum.ROW_MAJOR:
            shape_dim_0 = cute.size(self.bM) // copy_elems
            thread_layout = cute.make_layout((shape_dim_0, self.num_threads // shape_dim_0), stride=(1, shape_dim_0))
        value_layout = cute.make_layout((1, copy_elems)) if major_mode == utils.LayoutEnum.ROW_MAJOR else cute.make_layout((copy_elems, 1))
        return cute.make_tiled_copy_tv(atom_copy, thread_layout, value_layout)

    def raster_tile(self, i, j, f):
        new_i = i // f
        new_j = i % f + j * f
        return (new_i, new_j)

@cute.kernel
def unpooler_m001_reduce_kernel(partials: cute.Tensor, output: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    index = bidx * 128 + tidx
    if index < cute.size(output):
        value = cutlass.Float32(0.0)
        for split in cutlass.range(cute.size(partials, mode=[0]), unroll_full=True):
            value = value + partials[split, index]
        output[index] = value.to(cutlass.BFloat16)

@cute.jit
def unpooler_m001_reduce_launch(partials: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
    unpooler_m001_reduce_kernel(partials, output).launch(grid=((cute.size(output) + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream)

def unpooler_m001_fallback_builder(weight, m=None, n=None, k=None):
    m = 1 if m is None else int(m)
    k = int(weight.shape[1]) if k is None else int(k)
    n = (1024 if m <= 8 else int(weight.shape[0])) if n is None else int(n)
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError('unpooler_m001: CUDA BF16 weights required')
    if m < 1 or n < 1 or k < 32 or (n > weight.shape[0]) or (k > weight.shape[1]) or n % 8 or k % 8:
        raise ValueError('unpooler_m001: invalid aligned M/N/K')
    splits = 8 if k % 256 == 0 else 1
    part_k = k // splits
    prepared_weight = weight[:n, :k].contiguous()
    weight_view = from_dlpack(prepared_weight.as_strided((n, part_k, splits), (k, 1, part_k)), assumed_align=16)
    example_x = torch.empty((m, k), device=weight.device, dtype=torch.bfloat16)
    example_partials = torch.empty((splits, m, n), device=weight.device, dtype=torch.float32)
    example_y = torch.empty((m, n), device=weight.device, dtype=torch.bfloat16)
    op = unpooler_m001_gemm(cutlass.BFloat16, cutlass.Float32, cutlass.Float32, (1, 1, 1))
    compiled = cute.compile(op, weight_view, from_dlpack(example_x.as_strided((m, part_k, splits), (k, 1, part_k)), assumed_align=16), from_dlpack(example_partials.permute(2, 1, 0), assumed_align=16), make_fake_stream())
    reduce = cute.compile(unpooler_m001_reduce_launch, from_dlpack(example_partials.view(splits, m * n), assumed_align=16), from_dlpack(example_y.view(-1), assumed_align=16), make_fake_stream())

    def runner(x):
        if x.shape != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared_weight.device:
            raise ValueError('unpooler_m001: activation shape/dtype/device mismatch')
        x_contiguous = x.contiguous()
        partials = torch.empty((splits, m, n), dtype=torch.float32, device=x.device)
        output = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        compiled(weight_view, from_dlpack(x_contiguous.as_strided((m, part_k, splits), (k, 1, part_k)), assumed_align=16), from_dlpack(partials.permute(2, 1, 0), assumed_align=16), stream)
        reduce(from_dlpack(partials.view(splits, m * n), assumed_align=16), from_dlpack(output.view(-1), assumed_align=16), stream)
        return output
    return runner
'CPU template; unpooler_m001 is replaced separately in each independently editable case.'
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.base_dsl import dsl_user_op as unpooler_m001_dsl_user_op
from cutlass._mlir import ir as unpooler_m001_ir
from cutlass._mlir.dialects import llvm as unpooler_m001_llvm

@unpooler_m001_dsl_user_op
def unpooler_m001_load4(ptr, stream=False, *, loc=None, ip=None):
    op = 'ld.global.nc.L1::no_allocate.L2::256B.v4.u32' if stream else 'ld.global.nc.v4.u32'
    result = unpooler_m001_llvm.inline_asm(unpooler_m001_ir.Type.parse('!llvm.struct<(i32, i32, i32, i32)>'), [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)], op + ' {$0,$1,$2,$3}, [$4];', '=r,=r,=r,=r,l', has_side_effects=True, loc=loc, ip=ip)
    return tuple((cutlass.Uint32(unpooler_m001_llvm.extractvalue(cutlass.Uint32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4)))

@unpooler_m001_dsl_user_op
def unpooler_m001_mma(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    args = [v.ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)]
    result = unpooler_m001_llvm.inline_asm(unpooler_m001_ir.Type.parse('!llvm.struct<(f32, f32, f32, f32)>'), args, 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};', '=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f', has_side_effects=True, loc=loc, ip=ip)
    return tuple((cutlass.Float32(unpooler_m001_llvm.extractvalue(cutlass.Float32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4)))

class unpooler_m001_gs:

    def __init__(self, m, n, k, warps, unroll):
        self.m, self.n, self.k = (m, n, k)
        self.warps, self.unroll = (warps, unroll)
        self.tokens = (m + 7) // 8

    @cute.jit
    def __call__(self, w: cute.Tensor, x: cute.Tensor, y: cute.Tensor, stream: cuda.CUstream):
        self.kernel(w, x, y).launch(grid=(self.n // 16, 1, 1), block=(self.warps * 32, 1, 1), min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def load(self, w, x, tile, lane, warp, step, af, bf):
        for u in cutlass.range_constexpr(self.unroll):
            s = warp * (self.k // 32 // self.warps) + step + u
            wp = w.iterator + tile * (self.k // 32) * 512 + s * 512 + lane * 8
            lo = unpooler_m001_load4(wp, True)
            hi = unpooler_m001_load4(wp + 256, True)
            for r in cutlass.range_constexpr(4):
                af[u, r] = lo[r]
                af[u, r + 4] = hi[r]
            for j in cutlass.range_constexpr(self.tokens):
                tok = j * 8 + lane // 4
                v = (cutlass.Uint32(0), cutlass.Uint32(0), cutlass.Uint32(0), cutlass.Uint32(0))
                if tok < self.m:
                    v = unpooler_m001_load4(x.iterator + tok * self.k + s * 32 + 8 * (lane % 4))
                for r in cutlass.range_constexpr(4):
                    bf[u, j, r] = v[r]

    @cute.jit
    def compute(self, af, bf, acc):
        for u in cutlass.range_constexpr(self.unroll):
            for j in cutlass.range_constexpr(self.tokens):
                v = unpooler_m001_mma(af[u, 0], af[u, 4], af[u, 1], af[u, 5], bf[u, j, 0], bf[u, j, 1], acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3])
                v = unpooler_m001_mma(af[u, 2], af[u, 6], af[u, 3], af[u, 7], bf[u, j, 2], bf[u, j, 3], v[0], v[1], v[2], v[3])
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

def build_unpooler_m001(weight, m=None, n=None, k=None):
    m = 1 if m is None else int(m)
    n = (1024 if m <= 8 else int(weight.shape[0])) if n is None else int(n)
    k = int(weight.shape[1]) if k is None else int(k)
    if weight.dtype != torch.bfloat16 or not weight.is_cuda or m < 1 or n % 16 or k % 32 or (n > weight.shape[0]) or (k > weight.shape[1]):
        raise ValueError('invalid aligned BF16 projection shape')
    if m > 32 or k % 256:
        return unpooler_m001_fallback_builder(weight, m, n, k)
    warps = 32 if m == 1 else 16
    unroll = 2 if m == 1 else 4
    if k // 32 // warps % (2 * unroll) or k < 32 * warps:
        warps = 4
        unroll = 1
    if k // 32 // warps % (2 * unroll):
        return unpooler_m001_fallback_builder(weight, m, n, k)
    w = weight[:n, :k].contiguous().view(n // 16, 2, 8, k // 32, 4, 8).permute(0, 3, 1, 2, 4, 5).contiguous().view(-1)
    wc = from_dlpack(w, assumed_align=16)
    x = torch.empty((m * k,), device=w.device, dtype=torch.bfloat16)
    y = torch.empty((m * n,), device=w.device, dtype=torch.bfloat16)
    op = unpooler_m001_gs(m, n, k, warps, unroll)
    fn = cute.compile(op, wc, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), make_fake_stream())

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != w.device:
            raise ValueError('activation shape/dtype/device mismatch')
        xx = x.contiguous()
        y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        fn(wc, from_dlpack(xx.view(-1), assumed_align=16), from_dlpack(y.view(-1), assumed_align=16), cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    return runner
# ===== END unpooler_m001 =====

# ===== BEGIN unpooler_m008 | sha256=2da6750d4bbb91588bfc653c89749720e374d08e1358cff29dee10c6227022ce =====
import math
from typing import Tuple, Type
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack, make_fake_stream

class unpooler_m008_gemm:
    _FP16_BF16_DTYPES = (cutlass.Float16, cutlass.BFloat16)
    _FP8_DTYPES = (cutlass.Float8E4M3FN, cutlass.Float8E5M2)
    _MMA_SHAPE_FP16_BF16 = (16, 8, 16)
    _MMA_SHAPE_FP8 = (16, 8, 32)
    _CTA_TILER_FP16_BF16 = (16, 16, 32)
    _CTA_TILER_FP8 = (128, 128, 64)

    def __init__(self, ab_dtype: Type[cutlass.Numeric], c_dtype: Type[cutlass.Numeric], acc_dtype: Type[cutlass.Numeric], atom_layout_mnk: Tuple[int, int, int], is_m_major_c: bool=False):
        self.ab_dtype = ab_dtype
        self.c_dtype = c_dtype
        self.acc_dtype = acc_dtype
        self.is_fp8 = self.ab_dtype in self._FP8_DTYPES
        assert self.ab_dtype in self._FP16_BF16_DTYPES + self._FP8_DTYPES, 'ab_dtype must be one of Float16, BFloat16, Float8E4M3FN, Float8E5M2'
        self.cta_tiler = self._CTA_TILER_FP8 if self.is_fp8 else self._CTA_TILER_FP16_BF16
        self.num_stages = 4
        self.atom_layout_mnk = atom_layout_mnk
        atom_lay_M, atom_lay_N, atom_lay_K = self.atom_layout_mnk
        self.num_threads = atom_lay_M * atom_lay_N * atom_lay_K * 32
        self.bM, self.bN, self.bK = self.cta_tiler
        self.mma_inst_shape = self._MMA_SHAPE_FP8 if self.is_fp8 else self._MMA_SHAPE_FP16_BF16
        mmaM, mmaN, mmaK = self.mma_inst_shape
        if is_m_major_c:
            assert self.bM % (atom_lay_N * mmaM) == 0, 'bM must be divisible by MMA instruction'
            assert self.bN % (atom_lay_M * mmaN) == 0, 'bN must be divisible by MMA instruction'
        else:
            assert self.bM % (atom_lay_M * mmaM) == 0, 'bM must be divisible by MMA instruction'
            assert self.bN % (atom_lay_N * mmaN) == 0, 'bN must be divisible by MMA instruction'
        assert atom_lay_K == 1, 'this example does not support atom layout K > 1'
        assert self.bK % mmaK == 0, 'bK must be divisible by MMA instruction'
        assert self.num_stages >= 3, 'num_stages must be greater than or equal to 3'

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, stream: cuda.CUstream, epilogue_op: cutlass.Constexpr=lambda x: x):
        atom_layout_mnk = self.atom_layout_mnk
        self.a_major_mode = utils.LayoutEnum.from_tensor(mA)
        self.b_major_mode = utils.LayoutEnum.from_tensor(mB)
        self.c_major_mode = utils.LayoutEnum.from_tensor(mC)
        ab_copy_bits = 128
        sA_layout, sA_swizzle = self._make_smem_layout_AB(mA.element_type, self.a_major_mode, ab_copy_bits, (self.cta_tiler[0], self.cta_tiler[2], self.num_stages))
        sB_layout, sB_swizzle = self._make_smem_layout_AB(mB.element_type, self.b_major_mode, ab_copy_bits, (self.cta_tiler[1], self.cta_tiler[2], self.num_stages))
        sC_layout = self._make_smem_layout_C(mC.element_type, self.c_major_mode, ab_copy_bits, (self.cta_tiler[0], self.cta_tiler[1]))
        atom_async_copy = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL), mA.element_type, num_bits_per_copy=ab_copy_bits)
        tiled_copy_A = self._make_gmem_tiled_copy_AB(atom_async_copy, mA.element_type, self.a_major_mode, ab_copy_bits)
        tiled_copy_B = self._make_gmem_tiled_copy_AB(atom_async_copy, mB.element_type, self.b_major_mode, ab_copy_bits)
        c_copy_bits = 128
        atom_sync_copy = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mC.element_type, num_bits_per_copy=c_copy_bits)
        tiled_copy_C = self._make_gmem_tiled_copy_C(atom_sync_copy, mC.element_type, self.c_major_mode, c_copy_bits)
        if cutlass.const_expr(self.is_fp8):
            op = cute.nvgpu.warp.MmaFP8Op(self.ab_dtype, self.acc_dtype, self.mma_inst_shape)
        else:
            op = cute.nvgpu.warp.MmaF16BF16Op(self.ab_dtype, self.acc_dtype, self.mma_inst_shape)
        permutation_mnk = (atom_layout_mnk[0] * self.mma_inst_shape[0], atom_layout_mnk[1] * self.mma_inst_shape[1] * 2, atom_layout_mnk[2] * self.mma_inst_shape[2])
        tC = cute.make_layout(atom_layout_mnk)
        tiled_mma = cute.make_tiled_mma(op, tC, permutation_mnk=permutation_mnk)
        grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN, 1))
        raster_factor = 1
        grid_dim_n = cute.size(grid_dim[1])
        if grid_dim_n > 5:
            raster_factor = 8
        elif grid_dim_n > 2:
            raster_factor = 4
        elif grid_dim_n > 1:
            raster_factor = 2
        rasterization_remap_grid_dim = (cute.size(grid_dim[0]) * raster_factor, (cute.size(grid_dim[1]) + raster_factor - 1) // raster_factor, cute.size(grid_dim[2]))
        self.kernel(mA, mB, mC, sA_layout, sA_swizzle, sB_layout, sB_swizzle, sC_layout, tiled_copy_A, tiled_copy_B, tiled_copy_C, tiled_mma, raster_factor, epilogue_op).launch(grid=rasterization_remap_grid_dim, block=[self.num_threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, sA_layout: cute.Layout, sA_swizzle: cute.Swizzle, sB_layout: cute.Layout, sB_swizzle: cute.Swizzle, sC_layout: cute.ComposedLayout, tiled_copy_A: cute.TiledCopy, tiled_copy_B: cute.TiledCopy, tiled_copy_C: cute.TiledCopy, tiled_mma: cute.TiledMma, rasterization_factor: cutlass.Int32, epilogue_op: cutlass.Constexpr=lambda x: x):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN, 1))
        offset_tile_x, offset_tile_y = self.raster_tile(bidx, bidy, rasterization_factor)
        if grid_dim[0] <= offset_tile_x or grid_dim[1] <= offset_tile_y:
            pass
        else:
            tiler_coord = (offset_tile_x, offset_tile_y, None)
            gA = cute.local_tile(mA[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(1, None, 1))
            gB = cute.local_tile(mB[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(None, 1, 1))
            gC = cute.local_tile(mC[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(1, 1, None))
            residual_k = cute.size(mA, mode=[1]) - cutlass.Int32(self.bK) * cute.size(gA, mode=[2])
            gA = cute.domain_offset((0, residual_k, 0), gA)
            gB = cute.domain_offset((0, residual_k, 0), gB)
            gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
            gB = cute.make_tensor(gB.iterator.align(16), gB.layout)
            mcA = cute.make_identity_tensor(mA.layout.shape)
            mcB = cute.make_identity_tensor(mB.layout.shape)
            cA = cute.local_tile(mcA[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(1, None, 1))
            cB = cute.local_tile(mcB[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(None, 1, 1))
            cA = cute.domain_offset((0, residual_k, 0), cA)
            cB = cute.domain_offset((0, residual_k, 0), cB)

            @cute.struct
            class SharedStorageAB:
                a: cute.struct.Align[cute.struct.MemRange[mA.element_type, cute.cosize(sA_layout)], 16]
                b: cute.struct.Align[cute.struct.MemRange[mB.element_type, cute.cosize(sB_layout)], 16]

            @cute.struct
            class SharedStorageC:
                c: cute.struct.Align[cute.struct.MemRange[mC.element_type, cute.cosize(sC_layout)], 16]
            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(max(SharedStorageAB.size_in_bytes(), SharedStorageC.size_in_bytes()), byte_alignment=16)
            sA = SharedStorageAB(storage).a.get_tensor(sA_layout, swizzle=sA_swizzle)
            sB = SharedStorageAB(storage).b.get_tensor(sB_layout, swizzle=sB_swizzle)
            sC = SharedStorageC(storage).c.get_tensor(sC_layout)
            thr_copy_A = tiled_copy_A.get_slice(tidx)
            thr_copy_B = tiled_copy_B.get_slice(tidx)
            thr_copy_C = tiled_copy_C.get_slice(tidx)
            tAgA = thr_copy_A.partition_S(gA)
            tAsA = thr_copy_A.partition_D(sA)
            tBgB = thr_copy_B.partition_S(gB)
            tBsB = thr_copy_B.partition_D(sB)
            tCsC_epilogue = thr_copy_C.partition_S(sC)
            tCgC_epilogue = thr_copy_C.partition_D(gC)
            tAcA = thr_copy_A.partition_S(cA)
            tBcB = thr_copy_B.partition_S(cB)
            tApA = cute.make_rmem_tensor(cute.make_layout((tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])), stride=(cute.size(tAgA, mode=[1]), 1, 0)), cutlass.Boolean)
            tBpB = cute.make_rmem_tensor(cute.make_layout((tBsB.shape[0][1], cute.size(tBsB, mode=[1]), cute.size(tBsB, mode=[2])), stride=(cute.size(tBsB, mode=[1]), 1, 0)), cutlass.Boolean)
            for rest_v in range(tApA.shape[0]):
                for m in range(tApA.shape[1]):
                    tApA[rest_v, m, 0] = cute.elem_less(tAcA[(0, rest_v), m, 0, 0][0], mA.shape[0])
            for rest_v in range(tBpB.shape[0]):
                for n in range(tBpB.shape[1]):
                    tBpB[rest_v, n, 0] = cute.elem_less(tBcB[(0, rest_v), n, 0, 0][0], mB.shape[0])
            tAsA.fill(0)
            tBsB.fill(0)
            cute.arch.sync_threads()
            num_smem_stages = cute.size(tAsA, mode=[3])
            k_tile_count = cute.size(tAgA, mode=[3])
            k_tile_index = cutlass.Int32(0)
            for k in range(tApA.shape[2]):
                if cute.elem_less(cutlass.Int32(-1), tAcA[0, 0, k, 0][1]):
                    cute.copy(tiled_copy_A, tAgA[None, None, k, k_tile_index], tAsA[None, None, k, 0], pred=tApA[None, None, k])
            for k in range(tBpB.shape[2]):
                if cute.elem_less(cutlass.Int32(-1), tBcB[0, 0, k, 0][1]):
                    cute.copy(tiled_copy_B, tBgB[None, None, k, k_tile_index], tBsB[None, None, k, 0], pred=tBpB[None, None, k])
            k_tile_index = k_tile_index + 1
            cute.arch.cp_async_commit_group()
            for k_tile in range(1, num_smem_stages - 1):
                if k_tile == k_tile_count:
                    tApA.fill(0)
                    tBpB.fill(0)
                cute.copy(tiled_copy_A, tAgA[None, None, None, k_tile_index], tAsA[None, None, None, k_tile], pred=tApA)
                cute.copy(tiled_copy_B, tBgB[None, None, None, k_tile_index], tBsB[None, None, None, k_tile], pred=tBpB)
                k_tile_index = k_tile_index + 1
                cute.arch.cp_async_commit_group()
            thr_mma = tiled_mma.get_slice(tidx)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCsC = thr_mma.partition_C(sC)
            tCgC = thr_mma.partition_C(gC)
            tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            tCrC = tiled_mma.make_fragment_C(tCgC)
            tCrC.fill(0.0)
            if cutlass.const_expr(self.is_fp8):
                if cutlass.const_expr(self.a_major_mode == utils.LayoutEnum.ROW_MAJOR):
                    atom_copy_s2r_A = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x16x8bOp(False, 4), mA.element_type)
                else:
                    atom_copy_s2r_A = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mA.element_type, num_bits_per_copy=8)
                if cutlass.const_expr(self.b_major_mode == utils.LayoutEnum.ROW_MAJOR):
                    atom_copy_s2r_B = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x16x8bOp(False, 4), mB.element_type)
                else:
                    atom_copy_s2r_B = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mB.element_type, num_bits_per_copy=8)
            else:
                atom_copy_s2r_A = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(self.a_major_mode != utils.LayoutEnum.ROW_MAJOR, 4), mA.element_type)
                atom_copy_s2r_B = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_major_mode != utils.LayoutEnum.ROW_MAJOR, 4), mB.element_type)
            tiled_copy_s2r_A = cute.make_tiled_copy_A(atom_copy_s2r_A, tiled_mma)
            tiled_copy_s2r_B = cute.make_tiled_copy_B(atom_copy_s2r_B, tiled_mma)
            thr_copy_ldmatrix_A = tiled_copy_s2r_A.get_slice(tidx)
            thr_copy_ldmatrix_B = tiled_copy_s2r_B.get_slice(tidx)
            tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)
            tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)
            tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB)
            tCrB_copy_view = thr_copy_ldmatrix_B.retile(tCrB)
            smem_pipe_read = 0
            smem_pipe_write = num_smem_stages - 1
            tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
            tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]
            num_k_block = cute.size(tCrA, mode=[2])
            if num_k_block > 1:
                cute.arch.cp_async_wait_group(num_smem_stages - 2)
                cute.arch.sync_threads()
                cute.copy(tiled_copy_s2r_A, tCsA_p[None, None, 0], tCrA_copy_view[None, None, 0])
                cute.copy(tiled_copy_s2r_B, tCsB_p[None, None, 0], tCrB_copy_view[None, None, 0])
            for k_tile in range(k_tile_count):
                for k_block in cutlass.range(num_k_block, unroll_full=True):
                    if k_block == num_k_block - 1:
                        tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
                        tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]
                        cute.arch.cp_async_wait_group(num_smem_stages - 2)
                        cute.arch.sync_threads()
                    k_block_next = (k_block + 1) % num_k_block
                    cute.copy(tiled_copy_s2r_A, tCsA_p[None, None, k_block_next], tCrA_copy_view[None, None, k_block_next])
                    cute.copy(tiled_copy_s2r_B, tCsB_p[None, None, k_block_next], tCrB_copy_view[None, None, k_block_next])
                    if k_block == 0:
                        if k_tile + num_smem_stages - 1 < k_tile_count:
                            cute.copy(tiled_copy_A, tAgA[None, None, None, k_tile_index], tAsA[None, None, None, smem_pipe_write], pred=tApA)
                        if k_tile + num_smem_stages - 1 < k_tile_count:
                            cute.copy(tiled_copy_B, tBgB[None, None, None, k_tile_index], tBsB[None, None, None, smem_pipe_write], pred=tBpB)
                        k_tile_index = k_tile_index + 1
                        cute.arch.cp_async_commit_group()
                        smem_pipe_write = smem_pipe_read
                        smem_pipe_read = smem_pipe_read + 1
                        if smem_pipe_read == num_smem_stages:
                            smem_pipe_read = 0
                    cute.gemm(tiled_mma, tCrC, tCrA[None, None, k_block], tCrB[None, None, k_block], tCrC)
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            tCrD = cute.make_fragment_like(tCrC, self.c_dtype)
            tCrD[None] = epilogue_op(tCrC.load()).to(self.c_dtype)
            cute.autovec_copy(tCrD, tCsC)
            ceilM, ceilN, _ = cute.ceil_div(mC.shape, (self.bM, self.bN, 1))
            mcC = cute.make_identity_tensor((cute.size(ceilM) * self.cta_tiler[0], cute.size(ceilN) * self.cta_tiler[1], 1))
            cC = cute.local_tile(mcC[None, None, bidz], tiler=self.cta_tiler, coord=tiler_coord, proj=(1, 1, None))
            tCcC = thr_copy_C.partition_S(cC)
            tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
            cute.arch.sync_threads()
            cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)
            tCpC = cute.make_rmem_tensor(cute.make_layout((tCgC_epilogue.shape[0][1], cute.size(tCgC_epilogue, mode=[1]), cute.size(tCgC_epilogue, mode=[2])), stride=(cute.size(tCgC_epilogue, mode=[1]), 1, 0)), cutlass.Boolean)
            for rest_v in range(tCpC.shape[0]):
                for m in range(tCpC.shape[1]):
                    tCpC[rest_v, m, 0] = cute.elem_less(tCcC[(0, rest_v), m, 0][0], mC.shape[0])
            for rest_v in range(tCpC.shape[0]):
                for n in range(tCpC.shape[2]):
                    if cute.elem_less(tCcC[(0, rest_v), 0, n][1], mC.shape[1]):
                        cute.copy(tiled_copy_C, tCrC_epilogue[None, None, n], tCgC_epilogue[None, None, n], pred=tCpC[None, None, n])
        return

    def _make_smem_layout_AB(self, dtype, major_mode, copy_bits, smem_tiler):
        major_mode_size = smem_tiler[1] if major_mode == utils.LayoutEnum.ROW_MAJOR else smem_tiler[0]
        max_elems = 128 * 8 // dtype.width
        major_mode_size = min(major_mode_size, max_elems)
        swizzle_bits = int(math.log2(major_mode_size * dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)
        base_bits = int(math.log2(copy_bits // 8))
        shift_bits = int(math.log2(copy_bits // dtype.width))
        swizzle = cute.make_swizzle(swizzle_bits, base_bits, shift_bits)
        layout_atom_outer = cute.make_layout((8, major_mode_size), stride=(major_mode_size, 1)) if major_mode == utils.LayoutEnum.ROW_MAJOR else cute.make_layout((major_mode_size, 8), stride=(1, major_mode_size))
        layout = cute.tile_to_shape(layout_atom_outer, smem_tiler, (0, 1, 2))
        return (layout, swizzle)

    def _make_smem_layout_C(self, dtype, major_mode, copy_bits, smem_tiler):
        major_mode_size = smem_tiler[1] if major_mode == utils.LayoutEnum.ROW_MAJOR else smem_tiler[0]
        swizzle_bits = int(math.log2(major_mode_size * dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)
        layout_atom_outer = cute.make_layout((8, major_mode_size), stride=(major_mode_size, 1)) if major_mode == utils.LayoutEnum.ROW_MAJOR else cute.make_layout((major_mode_size, 8), stride=(1, major_mode_size))
        layout_atom = cute.make_composed_layout(cute.make_swizzle(swizzle_bits, 3, 4), 0, layout_atom_outer)
        if major_mode == utils.LayoutEnum.COL_MAJOR:
            layout_atom = cute.make_composed_layout(cute.make_swizzle(0, 3, 4), 0, layout_atom_outer)
        layout = cute.tile_to_shape(layout_atom, smem_tiler, (0, 1))
        return layout

    def _make_gmem_tiled_copy_AB(self, atom_copy, dtype, major_mode, copy_bits):
        copy_elems = copy_bits // dtype.width
        shape_dim_1 = cute.size(self.bK) // copy_elems
        thread_layout = cute.make_layout((self.num_threads // shape_dim_1, shape_dim_1), stride=(shape_dim_1, 1))
        if major_mode != utils.LayoutEnum.ROW_MAJOR:
            shape_dim_0 = cute.size(self.bM) // copy_elems
            thread_layout = cute.make_layout((shape_dim_0, self.num_threads // shape_dim_0), stride=(1, shape_dim_0))
        value_layout = cute.make_layout((1, copy_elems)) if major_mode == utils.LayoutEnum.ROW_MAJOR else cute.make_layout((copy_elems, 1))
        return cute.make_tiled_copy_tv(atom_copy, thread_layout, value_layout)

    def _make_gmem_tiled_copy_C(self, atom_copy, dtype, major_mode, copy_bits):
        copy_elems = copy_bits // dtype.width
        shape_dim_1 = cute.size(self.bN) // copy_elems
        thread_layout = cute.make_layout((self.num_threads // shape_dim_1, shape_dim_1), stride=(shape_dim_1, 1))
        if major_mode != utils.LayoutEnum.ROW_MAJOR:
            shape_dim_0 = cute.size(self.bM) // copy_elems
            thread_layout = cute.make_layout((shape_dim_0, self.num_threads // shape_dim_0), stride=(1, shape_dim_0))
        value_layout = cute.make_layout((1, copy_elems)) if major_mode == utils.LayoutEnum.ROW_MAJOR else cute.make_layout((copy_elems, 1))
        return cute.make_tiled_copy_tv(atom_copy, thread_layout, value_layout)

    def raster_tile(self, i, j, f):
        new_i = i // f
        new_j = i % f + j * f
        return (new_i, new_j)

@cute.kernel
def unpooler_m008_reduce_kernel(partials: cute.Tensor, output: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    index = bidx * 128 + tidx
    if index < cute.size(output):
        value = cutlass.Float32(0.0)
        for split in cutlass.range(cute.size(partials, mode=[0]), unroll_full=True):
            value = value + partials[split, index]
        output[index] = value.to(cutlass.BFloat16)

@cute.jit
def unpooler_m008_reduce_launch(partials: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
    unpooler_m008_reduce_kernel(partials, output).launch(grid=((cute.size(output) + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream)

def unpooler_m008_fallback_builder(weight, m=None, n=None, k=None):
    m = 8 if m is None else int(m)
    k = int(weight.shape[1]) if k is None else int(k)
    n = (1024 if m <= 8 else int(weight.shape[0])) if n is None else int(n)
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError('unpooler_m008: CUDA BF16 weights required')
    if m < 1 or n < 1 or k < 32 or (n > weight.shape[0]) or (k > weight.shape[1]) or n % 8 or k % 8:
        raise ValueError('unpooler_m008: invalid aligned M/N/K')
    splits = 8 if k % 256 == 0 else 1
    part_k = k // splits
    prepared_weight = weight[:n, :k].contiguous()
    weight_view = from_dlpack(prepared_weight.as_strided((n, part_k, splits), (k, 1, part_k)), assumed_align=16)
    example_x = torch.empty((m, k), device=weight.device, dtype=torch.bfloat16)
    example_partials = torch.empty((splits, m, n), device=weight.device, dtype=torch.float32)
    example_y = torch.empty((m, n), device=weight.device, dtype=torch.bfloat16)
    op = unpooler_m008_gemm(cutlass.BFloat16, cutlass.Float32, cutlass.Float32, (1, 1, 1))
    compiled = cute.compile(op, weight_view, from_dlpack(example_x.as_strided((m, part_k, splits), (k, 1, part_k)), assumed_align=16), from_dlpack(example_partials.permute(2, 1, 0), assumed_align=16), make_fake_stream())
    reduce = cute.compile(unpooler_m008_reduce_launch, from_dlpack(example_partials.view(splits, m * n), assumed_align=16), from_dlpack(example_y.view(-1), assumed_align=16), make_fake_stream())

    def runner(x):
        if x.shape != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared_weight.device:
            raise ValueError('unpooler_m008: activation shape/dtype/device mismatch')
        x_contiguous = x.contiguous()
        partials = torch.empty((splits, m, n), dtype=torch.float32, device=x.device)
        output = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        compiled(weight_view, from_dlpack(x_contiguous.as_strided((m, part_k, splits), (k, 1, part_k)), assumed_align=16), from_dlpack(partials.permute(2, 1, 0), assumed_align=16), stream)
        reduce(from_dlpack(partials.view(splits, m * n), assumed_align=16), from_dlpack(output.view(-1), assumed_align=16), stream)
        return output
    return runner
'CPU template; unpooler_m008 is replaced separately in each independently editable case.'
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack, make_fake_stream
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

def build_unpooler_m008(weight, m=None, n=None, k=None):
    m = 8 if m is None else int(m)
    n = (1024 if m <= 8 else int(weight.shape[0])) if n is None else int(n)
    k = int(weight.shape[1]) if k is None else int(k)
    if weight.dtype != torch.bfloat16 or not weight.is_cuda or m < 1 or n % 16 or k % 32 or (n > weight.shape[0]) or (k > weight.shape[1]):
        raise ValueError('invalid aligned BF16 projection shape')
    if m > 32 or k % 256:
        return unpooler_m008_fallback_builder(weight, m, n, k)
    warps = 32 if m == 1 else 32
    unroll = 2 if m == 1 else 2
    if k // 32 // warps % (2 * unroll) or k < 32 * warps:
        warps = 4
        unroll = 1
    if k // 32 // warps % (2 * unroll):
        return unpooler_m008_fallback_builder(weight, m, n, k)
    w = weight[:n, :k].contiguous().view(n // 16, 2, 8, k // 32, 4, 8).permute(0, 3, 1, 2, 4, 5).contiguous().view(-1)
    wc = from_dlpack(w, assumed_align=16)
    x = torch.empty((m * k,), device=w.device, dtype=torch.bfloat16)
    y = torch.empty((m * n,), device=w.device, dtype=torch.bfloat16)
    op = unpooler_m008_gs(m, n, k, warps, unroll)
    fn = cute.compile(op, wc, from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16), make_fake_stream())

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != w.device:
            raise ValueError('activation shape/dtype/device mismatch')
        xx = x.contiguous()
        y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        fn(wc, from_dlpack(xx.view(-1), assumed_align=16), from_dlpack(y.view(-1), assumed_align=16), cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
        return y
    return runner
# ===== END unpooler_m008 =====

# ===== BEGIN unpooler_m256 | sha256=4b1fc1322cc6ed1757fc70b3b51d7b31719ef39a77b85a5e9636d41965eb3c57 =====
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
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

class unpooler_m256_FallbackGemm:

    def __init__(self, acc_dtype: type[cutlass.Numeric], tile_shape_mn: tuple[int, int], cluster_shape_mn: tuple[int, int]):
        self.acc_dtype = acc_dtype
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_inst_shape_mn = None
        self.tile_shape_mnk = (*tile_shape_mn, 1)
        self.atom_layout_mnk = (2, 1, 1) if self.tile_shape_mnk[0] > 64 and self.tile_shape_mnk[1] > 128 else (1, 1, 1)
        self.num_mcast_ctas_a = None
        self.num_mcast_ctas_b = None
        self.is_a_mcast = False
        self.is_b_mcast = False
        self.tiled_mma = None
        self.occupancy = 1
        self.mma_warp_groups = math.prod(self.atom_layout_mnk)
        self.num_threads_per_warp_group = 128
        self.threads_per_cta = self.mma_warp_groups * self.num_threads_per_warp_group
        self.smem_capacity = utils.get_smem_capacity_in_bytes('sm_90')
        self.ab_stage = None
        self.epi_stage = None
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.epi_smem_layout_staged = None
        self.epi_tile = None
        self.shared_storage = None
        self.buffer_align_bytes = 1024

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
        self.epi_tile = sm90_utils.compute_tile_shape_or_override(self.tile_shape_mnk, self.c_dtype, is_cooperative=is_cooperative)
        self.ab_stage, self.epi_stage = self._compute_stages(self.tile_shape_mnk, self.a_dtype, self.b_dtype, self.smem_capacity, self.occupancy)
        self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged = self._make_smem_layouts(self.tile_shape_mnk, self.epi_tile, self.a_dtype, self.a_layout, self.b_dtype, self.b_layout, self.ab_stage, self.c_dtype, self.c_layout, self.epi_stage)

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, stream: cuda.CUstream):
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
            raise TypeError('a_dtype should be float16 or float8')
        self._setup_attributes()
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(a, self.a_smem_layout_staged, (self.tile_shape_mnk[0], self.tile_shape_mnk[2]), self.cluster_shape_mn[1])
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(b, self.b_smem_layout_staged, (self.tile_shape_mnk[1], self.tile_shape_mnk[2]), self.cluster_shape_mn[0])
        tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(c, self.epi_smem_layout_staged, self.epi_tile)
        grid = self._compute_grid(c, self.tile_shape_mnk, self.cluster_shape_mn)

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)], self.buffer_align_bytes]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged)], self.buffer_align_bytes]
        self.shared_storage = SharedStorage
        self.kernel(tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_c, tma_tensor_c, self.tiled_mma, self.cta_layout_mnk, self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_smem_layout_staged).launch(grid=grid, block=[self.threads_per_cta, 1, 1], cluster=(*self.cluster_shape_mn, 1), stream=stream)
        return

    @cute.kernel
    def kernel(self, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor, tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor, tma_atom_c: cute.CopyAtom, mC_mnl: cute.Tensor, tiled_mma: cute.TiledMma, cta_layout_mnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout, epi_smem_layout_staged: cute.ComposedLayout):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
        bidx, bidy, bidz = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        cidx, cidy, _ = cute.arch.cluster_idx()
        cdimx, cdimy, _ = cute.arch.cluster_dim()
        cluster_id = cidx + cdimx * cidy
        group_size_m = cutlass.min(8, cdimx)
        s_shape = ((group_size_m, cdimx // group_size_m), cdimy)
        s_stride = ((1, cdimy * group_size_m), group_size_m)
        s_layout = cute.make_layout(s_shape, stride=s_stride)
        num_reg_cids = cute.size(s_shape)
        cid_m, cid_n = s_layout.get_flat_coord(cluster_id % num_reg_cids)
        if cluster_id >= num_reg_cids:
            tail_size_m = cdimx % group_size_m
            tail_layout = cute.make_layout((tail_size_m, cdimy), stride=(1, tail_size_m))
            tail_cid = cluster_id - num_reg_cids
            tail_cid_m, tail_cid_n = tail_layout.get_flat_coord(tail_cid)
            cid_m = cute.size(s_shape, mode=[0]) + tail_cid_m
            cid_n = tail_cid_n
        bidx_in_cluster = cute.arch.block_in_cluster_idx()
        pid_m = cid_m * self.cluster_shape_mn[0] + bidx_in_cluster[0]
        pid_n = cid_n * self.cluster_shape_mn[1] + bidx_in_cluster[1]
        tile_coord_mnkl = (pid_m, pid_n, None, bidz)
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
        num_warps = self.threads_per_cta // 32
        consumer_arrive_cnt = mcast_size * num_warps
        mainloop_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_arrive_cnt)
        cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(barrier_storage=mainloop_pipeline_array_ptr, num_stages=self.ab_stage, producer_group=mainloop_pipeline_producer_group, consumer_group=mainloop_pipeline_consumer_group, tx_count=tma_copy_bytes, cta_layout_vmnk=cta_layout_vmnk, defer_sync=True)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sC_ptr = cute.recast_ptr(sA.iterator, epi_smem_layout_staged.inner, dtype=self.c_dtype)
        sC = cute.make_tensor(sC_ptr, epi_smem_layout_staged.outer)
        gA_mkl = cute.local_tile(mA_mkl, self.tile_shape_mnk, tile_coord_mnkl, proj=(1, None, 1))
        gB_nkl = cute.local_tile(mB_nkl, self.tile_shape_mnk, tile_coord_mnkl, proj=(None, 1, 1))
        gC_mnl = cute.local_tile(mC_mnl, self.tile_shape_mnk, tile_coord_mnkl, proj=(1, 1, None))
        warp_group_idx = cute.arch.make_warp_uniform(tidx // self.num_threads_per_warp_group)
        warp_group_thread_layout = cute.make_layout(self.mma_warp_groups, stride=self.num_threads_per_warp_group)
        thr_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx))
        tCgC = thr_mma.partition_C(gC_mnl)
        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        a_cta_crd = cluster_coord_mnk[1]
        sA_for_tma_partition = cute.group_modes(sA, 0, 2)
        gA_for_tma_partition = cute.group_modes(gA_mkl, 0, 2)
        tAsA, tAgA_mkl = cute.nvgpu.cpasync.tma_partition(tma_atom_a, a_cta_crd, a_cta_layout, sA_for_tma_partition, gA_for_tma_partition)
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        sB_for_tma_partition = cute.group_modes(sB, 0, 2)
        gB_for_tma_partition = cute.group_modes(gB_nkl, 0, 2)
        tBsB, tBgB_nkl = cute.nvgpu.cpasync.tma_partition(tma_atom_b, b_cta_crd, b_cta_layout, sB_for_tma_partition, gB_for_tma_partition)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        acc_shape = tCgC.shape
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        k_tile_cnt = cute.size(gA_mkl, mode=[2])
        prefetch_k_tile_cnt = cutlass.max(cutlass.min(self.ab_stage, k_tile_cnt), 0)
        mainloop_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
        if warp_idx == 0:
            for prefetch_idx in cutlass.range(prefetch_k_tile_cnt, unroll=1):
                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                mainloop_pipeline.producer_commit(mainloop_producer_state)
                mainloop_producer_state.advance()
        k_pipe_mmas = 1
        mainloop_consumer_read_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
        mainloop_consumer_release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
        peek_ab_full_status = cutlass.Boolean(1)
        if mainloop_consumer_read_state.count < k_tile_cnt:
            peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
        num_k_blocks = cute.size(tCrA, mode=[2])
        for k_tile in cutlass.range_constexpr(k_pipe_mmas):
            mainloop_pipeline.consumer_wait(mainloop_consumer_read_state, peek_ab_full_status)
            cute.nvgpu.warpgroup.fence()
            for k_block_idx in cutlass.range(num_k_blocks, unroll_full=True):
                k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                tCrA_1phase = tCrA[k_block_coord]
                tCrB_1phase = tCrB[k_block_coord]
                cute.gemm(tiled_mma, accumulators, tCrA_1phase, tCrB_1phase, accumulators)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.commit_group()
            mainloop_consumer_read_state.advance()
            peek_ab_full_status = cutlass.Boolean(1)
            if mainloop_consumer_read_state.count < k_tile_cnt:
                peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
        for k_tile in cutlass.range(k_pipe_mmas, k_tile_cnt, 1, unroll=1):
            mainloop_pipeline.consumer_wait(mainloop_consumer_read_state, peek_ab_full_status)
            cute.nvgpu.warpgroup.fence()
            for k_block_idx in cutlass.range(num_k_blocks, unroll_full=True):
                k_block_coord = (None, None, k_block_idx, mainloop_consumer_read_state.index)
                tCrA_1phase = tCrA[k_block_coord]
                tCrB_1phase = tCrB[k_block_coord]
                cute.gemm(tiled_mma, accumulators, tCrA_1phase, tCrB_1phase, accumulators)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)
            mainloop_pipeline.consumer_release(mainloop_consumer_release_state)
            mainloop_consumer_read_state.advance()
            mainloop_consumer_release_state.advance()
            peek_ab_full_status = cutlass.Boolean(1)
            if mainloop_consumer_read_state.count < k_tile_cnt:
                peek_ab_full_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_read_state)
            if warp_idx == 0 and mainloop_producer_state.count < k_tile_cnt:
                mainloop_pipeline.producer_acquire(mainloop_producer_state)
                tAgA_k = tAgA_mkl[None, mainloop_producer_state.count]
                tAsA_pipe = tAsA[None, mainloop_producer_state.index]
                tBgB_k = tBgB_nkl[None, mainloop_producer_state.count]
                tBsB_pipe = tBsB[None, mainloop_producer_state.index]
                cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=a_mcast_mask)
                cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=mainloop_pipeline.producer_get_barrier(mainloop_producer_state), mcast_mask=b_mcast_mask)
                mainloop_pipeline.producer_commit(mainloop_producer_state)
                mainloop_producer_state.advance()
        cute.nvgpu.warpgroup.wait_group(0)
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            cute.arch.sync_threads()
        copy_atom_r2s = sm90_utils.sm90_get_smem_store_op(self.c_layout, elem_ty_d=self.c_dtype, elem_ty_acc=self.acc_dtype)
        copy_atom_C = cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 4), self.c_dtype)
        tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
        tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sD = thr_copy_r2s.partition_D(sC)
        tRS_rAcc = tiled_copy_r2s.retile(accumulators)
        rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
        tRS_rD_layout = cute.make_layout(rD_shape[:3])
        tRS_rD = cute.make_rmem_tensor_like(tRS_rD_layout, self.acc_dtype)
        size_tRS_rD = cute.size(tRS_rD)
        sepi_for_tma_partition = cute.group_modes(sC, 0, 2)
        tCgC_for_tma_partition = cute.zipped_divide(gC_mnl, self.epi_tile)
        bSG_sD, bSG_gD = cute.nvgpu.cpasync.tma_partition(tma_atom_c, 0, cute.make_layout(1), sepi_for_tma_partition, tCgC_for_tma_partition)
        epi_tile_num = cute.size(tCgC_for_tma_partition, mode=[1])
        epi_tile_shape = tCgC_for_tma_partition.shape[1]
        epi_tile_layout = cute.make_layout(epi_tile_shape, stride=(epi_tile_shape[1], 1))
        c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_cta)
        c_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.epi_stage, producer_group=c_producer_group)
        for epi_idx in cutlass.range_constexpr(epi_tile_num):
            for epi_v in cutlass.range_constexpr(size_tRS_rD):
                tRS_rD[epi_v] = tRS_rAcc[epi_idx * size_tRS_rD + epi_v]
            tRS_rD_out = cute.make_rmem_tensor_like(tRS_rD_layout, self.c_dtype)
            acc_vec = tRS_rD.load()
            tRS_rD_out.store(acc_vec.to(self.c_dtype))
            epi_buffer = epi_idx % cute.size(tRS_sD, mode=[3])
            cute.copy(tiled_copy_r2s, tRS_rD_out, tRS_sD[None, None, None, epi_buffer])
            cute.arch.fence_proxy('async.shared', space='cta')
            pipeline.sync(barrier_id=1)
            gmem_coord = epi_tile_layout.get_hier_coord(epi_idx)
            if warp_idx == 0:
                cute.copy(tma_atom_c, bSG_sD[None, epi_buffer], bSG_gD[None, gmem_coord])
                c_pipeline.producer_commit()
                c_pipeline.producer_acquire()
            pipeline.sync(barrier_id=1)
        if warp_idx == 0:
            c_pipeline.producer_tail()
        return

    @staticmethod
    def _compute_stages(tile_shape_mnk: tuple[int, int, int], a_dtype: type[cutlass.Numeric], b_dtype: type[cutlass.Numeric], smem_capacity: int, occupancy: int) -> tuple[int, int]:
        epi_stage = 4
        epi_bytes = 0
        a_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        b_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        ab_bytes_per_stage = cute.size(a_shape) * a_dtype.width // 8 + cute.size(b_shape) * b_dtype.width // 8
        mbar_helpers_bytes = 1024
        ab_stage = (smem_capacity // occupancy - mbar_helpers_bytes - epi_bytes) // ab_bytes_per_stage
        return (ab_stage, epi_stage)

    @staticmethod
    def _make_smem_layouts(tile_shape_mnk: tuple[int, int, int], epi_tile: tuple[int, int], a_dtype: type[cutlass.Numeric], a_layout: utils.LayoutEnum, b_dtype: type[cutlass.Numeric], b_layout: utils.LayoutEnum, ab_stage: int, c_dtype: type[cutlass.Numeric], c_layout: utils.LayoutEnum, epi_stage: int) -> tuple[cute.ComposedLayout, cute.ComposedLayout, cute.ComposedLayout]:
        a_smem_layout_staged = sm90_utils.make_smem_layout_a(a_layout, tile_shape_mnk, a_dtype, ab_stage)
        b_smem_layout_staged = sm90_utils.make_smem_layout_b(b_layout, tile_shape_mnk, b_dtype, ab_stage)
        epi_smem_layout_staged = sm90_utils.make_smem_layout_epi(c_dtype, c_layout, epi_tile, epi_stage)
        return (a_smem_layout_staged, b_smem_layout_staged, epi_smem_layout_staged)

    @staticmethod
    def _compute_grid(c: cute.Tensor, tile_shape_mnk: tuple[int, int, int], cluster_shape_mn: tuple[int, int]) -> tuple[int, int, int]:
        c_shape = (tile_shape_mnk[0], tile_shape_mnk[1])
        gc = cute.zipped_divide(c, tiler=c_shape)
        cluster_shape_mnl = (*cluster_shape_mn, 1)
        clusters = cute.ceil_div(cute.get(gc.layout, mode=[1]).shape, cluster_shape_mnl)
        grid = tuple((x * y for x, y in zip(clusters, cluster_shape_mnl)))
        return grid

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
        valid_ab_dtypes = {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.Uint8, cutlass.Int8}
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
        acc_ab_compatibility = {cutlass.Float32: {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Uint8, cutlass.Int8}}
        if a_dtype not in acc_ab_compatibility[acc_dtype]:
            is_valid = False
        acc_c_compatibility = {cutlass.Float32: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Float16: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}, cutlass.Int32: {cutlass.Float32, cutlass.Float16, cutlass.BFloat16, cutlass.Int32, cutlass.Int8, cutlass.Uint8}}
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

def unpooler_m256_build_fallback(weight, m=None, n=None, k=None):
    m = 256 if m is None else int(m)
    n = (1024 if 'unpooler' == 'unpooler' and m <= 8 else 8192) if n is None else int(n)
    k = 4096 if k is None else int(k)
    if m < 1 or n < 1 or n > weight.shape[0] or (k != weight.shape[1]):
        raise ValueError('invalid projection dimensions')
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise TypeError('this projection requires CUDA BF16 weights')
    if n % 8 or k % 8:
        raise ValueError('TMA contiguous dimensions must be aligned to 16 bytes')
    prepared_weight = weight[:n].contiguous()
    weight_3d = prepared_weight.unsqueeze(0).permute(1, 2, 0)
    cute_weight = from_dlpack(weight_3d, assumed_align=16)
    synthetic_x = torch.zeros((1, m, k), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    synthetic_out = torch.empty((1, m, n), device=weight.device, dtype=torch.bfloat16).permute(1, 2, 0)
    cute_x = from_dlpack(synthetic_x, assumed_align=16)
    cute_out = from_dlpack(synthetic_out, assumed_align=16)
    gemm = unpooler_m256_FallbackGemm(cutlass.Float32, (64, 64), (1, 1))
    stream = cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
    compiled = cute.compile(gemm, cute_x, cute_weight, cute_out, stream)
    compiled(cute_x, cute_weight, cute_out, stream)

    def runner(x):
        if tuple(x.shape) != (m, k) or x.dtype != torch.bfloat16 or x.device != prepared_weight.device:
            raise ValueError('input does not match this prepared projection')
        x_3d = x.contiguous().unsqueeze(0).permute(1, 2, 0)
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        compiled(from_dlpack(x_3d, assumed_align=16), cute_weight, from_dlpack(out.unsqueeze(0).permute(1, 2, 0), assumed_align=16), stream)
        return out
    return runner
from typing import Optional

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
        return unpooler_m256_build_fallback(weight, m=m, n=n, k=k)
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
# ===== END unpooler_m256 =====

_CASE_BUILDERS = {('qkv_gate', 128): build_qkv_gate_m128, ('o', 1): build_o_m001, ('o', 8): build_o_m008, ('o', 128): build_o_m128, ('o', 256): build_o_m256, ('pooler', 128): build_pooler_m128, ('pooler', 256): build_pooler_m256, ('unpooler', 1): build_unpooler_m001, ('unpooler', 8): build_unpooler_m008, ('unpooler', 256): build_unpooler_m256}
_CASE_SHAPES = {('qkv_gate', 128): (2304, 8192), ('o', 1): (8192, 1024), ('o', 8): (8192, 1024), ('o', 128): (8192, 1024), ('o', 256): (8192, 1024), ('pooler', 128): (4096, 8192), ('pooler', 256): (4096, 8192), ('unpooler', 1): (1024, 4096), ('unpooler', 8): (1024, 4096), ('unpooler', 256): (8192, 4096)}
_JY_CASES = [('qkv_gate', 128), ('o', 1), ('o', 8), ('o', 128), ('o', 256), ('pooler', 128), ('pooler', 256), ('unpooler', 1), ('unpooler', 8), ('unpooler', 256)]


# ==============================================================================================================
# Own cases: one hard-coded kernel per scored case (dev/percase/cases/*.cu), one extension.
# ==============================================================================================================
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

EXTENSION = "pc_engine_v20"
BKM128 = ('unpooler',)
PC_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#include <cudaTypedefs.h>
#include <cuda.h>
#include <cublasLt.h>
#include <cstdint>

// ===== case qkv_gate_m1: proj_bkz<8, 9, 2, 3, 3, 2, 3, 0, 1> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_qkv_gate_m1 {
constexpr int BN = 8;
constexpr int CS = 9;
constexpr int KC = 2;
constexpr int CWG = 3;
constexpr int SP = 3;
constexpr int NACC = 2;
constexpr int LEAN = 3;
constexpr int PRE = 0;
constexpr int FMT = 1;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t bg_mapa(const void* local, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}
// 16 bytes into another CTA's shared memory, completing on that CTA's mbarrier by byte count (no fence needed).
__device__ __forceinline__ void bg_st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bg_wait_cluster(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
// ---- bulk-fed swapped WGMMA engine ("bk"): see tools/make_bk_variant.py.
__device__ __forceinline__ void bk_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// ---- compressed bulk-fed swapped WGMMA engine ("bkz"), register-A form: see tools/make_bkz_variant.py, tools/bkz.py.
__device__ __forceinline__ uint32_t bkz_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Four BF16 words from four sign/mantissa bytes s and four exponent bytes e: w = sign << 15 | e << 7 | mantissa.
__device__ __forceinline__ void bkz_words(uint32_t s, uint32_t e, uint32_t& w01, uint32_t& w23) {
    const uint32_t lo = bkz_bitsel(e << 7, s, 0x80808080u);  // low bytes: e & 1, mantissa
    const uint32_t hi = bkz_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, e >> 1
    w01 = __byte_perm(lo, hi, 0x5140);
    w23 = __byte_perm(lo, hi, 0x7362);
}
// BKZ2b (dev/patch_bkz2b.py): eight elements' A-fragment words from their low bytes (loA: elements 0-3, loB: 4-7),
// their nibble word nw (bits 0-2 gA, 3 sB, 4-6 gB, 7 sA per byte) and the rows' high-byte bases c4 (bytes C', C', C'', C'').
__device__ __forceinline__ void bkz2b_words(uint32_t loA, uint32_t loB, uint32_t nw, uint32_t c4, uint32_t* f) {
    const uint32_t hiA = c4 + (nw & 0x87878787u);
    const uint32_t hiB = c4 + ((nw >> 4) & 0x07070707u) + ((nw << 4) & 0x80808080u);
    f[0] = __byte_perm(loA, hiA, 0x5140);
    f[1] = __byte_perm(loA, hiA, 0x7362);
    f[2] = __byte_perm(loB, hiB, 0x5140);
    f[3] = __byte_perm(loB, hiB, 0x7362);
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
template <int R> __device__ __forceinline__ void fence_frag(uint32_t* a) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
// ---- lean bkz consumer helpers (dev/patch_bkz_percase.py): 32-bit shared addresses, pinned thread constants
__device__ __forceinline__ uint32_t bkl_pin(uint32_t v) {  // an opaque copy: ptxas keeps it, cannot recompute it
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u8(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint2 bkl_v2(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint4 bkl_v4(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void bkl_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bkl_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// ---- fused two-box decode (dev/patch_bkz_fuse2.py): both boxes' shared loads first, straight-line decode, then the
// rare raw-box / raw-row patches; same output as bkz_decode_frag_a on each box
__device__ __forceinline__ void bkz_words_box_a(uint32_t h0, uint32_t h1, uint4 s0, uint4 s1, uint4 n, uint32_t* f) {
    const uint32_t b4 = __byte_perm(h0, h1, 0x4400);
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const uint32_t nw[4] = {n.x, n.y, n.z, n.w};
    {
#pragma unroll
        for (int q = 0; q < 4; q++) bkz2b_words(sw[2 * q], sw[2 * q + 1], nw[q], b4, f + 4 * q);
    }
}
__device__ __forceinline__ void bkz_patch_a(uint32_t cbox, int size, uint32_t h0, uint32_t h1, uint32_t* f,
                                            uint32_t o_raw, uint32_t o_rawbox) {
    if (size == 8192) {  // raw box: the fragments verbatim
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 v = bkl_v4(cbox + o_rawbox + 16 * j);
            f[4 * j] = v.x; f[4 * j + 1] = v.y; f[4 * j + 2] = v.z; f[4 * j + 3] = v.w;
        }
        return;
    }
    if (h0 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h0 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q] = bkl_u32(rr + 32 * q); f[4 * q + 2] = bkl_u32(rr + 32 * q + 16); }
    }
    if (h1 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h1 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q + 1] = bkl_u32(rr + 32 * q); f[4 * q + 3] = bkl_u32(rr + 32 * q + 16); }
    }
}
__device__ __forceinline__ void bkz_decode2_a(uint32_t c0, int sz0, int sz1, uint32_t* f, uint32_t o_hdr, uint32_t o_s,
                                              uint32_t o_n, uint32_t o_raw, uint32_t o_rawbox) {
    const uint32_t c1 = c0 + (uint32_t)sz0;
    const uint32_t h00 = bkl_u8(c0 + o_hdr), h01 = bkl_u8(c0 + o_hdr + 8);
    const uint32_t h10 = bkl_u8(c1 + o_hdr), h11 = bkl_u8(c1 + o_hdr + 8);
    const uint4 s00 = bkl_v4(c0 + o_s), s01 = bkl_v4(c0 + o_s + 16), n0 = bkl_v4(c0 + o_n);
    const uint4 s10 = bkl_v4(c1 + o_s), s11 = bkl_v4(c1 + o_s + 16), n1 = bkl_v4(c1 + o_n);
    bkz_words_box_a(h00, h01, s00, s01, n0, f);
    bkz_words_box_a(h10, h11, s10, s11, n1, f + 16);
    if (sz0 != 6208) bkz_patch_a(c0, sz0, h00, h01, f, o_raw, o_rawbox);  // warpgroup-uniform branch (box sizes)
    if (sz1 != 6208) bkz_patch_a(c1, sz1, h10, h11, f + 16, o_raw, o_rawbox);
}
// the largest x ring (cs .. xs slots) that fits beside the weight ring and the rest of shared memory
__host__ __device__ constexpr int bkz_xs_fit(int cs, int fixed, int xb, int xs) {
    return fixed + xs * (xb + 8) <= 227 * 1024 || xs <= cs ? xs : bkz_xs_fit(cs, fixed, xb, xs - 1);
}
struct BkzShape {
    static constexpr int UNITS = 4;                           // 16-row x BN units (one per consumer warp), all owned by rank SP - 1
    static constexpr int UNIT_FLOATS = 16 * BN;
    static constexpr int RECV = SP > 1 ? (SP - 1) * UNITS * UNIT_FLOATS * 4 : 0;
    static constexpr int CB = KC * 8192;                      // compressed capacity per stage (a raw box is 8 KB)
    static constexpr int XB = KC * BN * 128;                  // x per stage
    static constexpr int CSLOT = CB;                          // weight slot: freed once decoded
    static constexpr int OP_ = 128 + 16;
    static constexpr int REST = ((BN * OP_ + 1023) / 1024) * 1024 + (CWG - 1) * 128 * (BN / 2) * 4 +
                                (SP > 1 ? (SP - 1) * 4 * 16 * BN * 4 : 0) + (2 * CS + 1) * 8 +
                                ((CS * KC * 4 + 7) / 8) * 8 + 520;  // the rest of smem_bytes at K = 8192
    static constexpr int XS = bkz_xs_fit(CS, CS * CB + REST, XB, CS + CWG);  // x slots: held until their WGMMAs retire
    static constexpr int CRING = CS * CSLOT + XS * XB;
    static constexpr int OP = 128 + 16;                       // staged BF16 token row pitch (64 columns + 16 bytes)
    static constexpr int OUT_STAGE = ((BN * OP + 1023) / 1024) * 1024;
    static constexpr int THREADS = 128 * CWG + 32;
    static constexpr int RED = (CWG - 1) * 128 * (BN / 2) * 4;  // the other warpgroups' FP32 partials
    static constexpr int SIZES = ((CS * KC * 4 + 7) / 8) * 8;  // int32 box sizes per slot (producer-written)
    static __host__ __device__ constexpr int smem_bytes(int K) {
        return CRING + OUT_STAGE + RED + RECV + (2 * CS + 1 + XS) * 8 + SIZES + ((K / 64 + 1) * 4 + 7) / 8 * 8;
    }
};
// Threads 0..128 CWG - 1: the consumer warpgroups (W rows 64 rt.., BN tokens; warpgroup g runs stages g, g + CWG, ...);
// the last warp: the producer (one thread issues).
struct BkzFirst { int32_t o0[160]; };
// per CTA (rt SP + ks): byte offset of its first box (prepare)
struct BkzPre { int32_t o[160 * 37]; };
__device__ __forceinline__ void bkz_expect_tx(uint64_t* bar, uint32_t bytes) {  // expect bytes, no arrive
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

__global__ void __launch_bounds__(128 * CWG + 32, 1) kern(const uint8_t* __restrict__ wz, const int32_t* __restrict__ off,
                                                              const __grid_constant__ BkzFirst first,
                                                              const __grid_constant__ CUtensorMap tx,
                                                              __nv_bfloat16* __restrict__ out, int M, int Nout, int K) {
    using G = BkzShape;
    static_assert(CS % CWG == 0 && CS >= 2 * CWG, "a ring slot must always belong to one consumer warpgroup (phase order)");
    static_assert(CWG >= 1 && CWG <= 4 && (KC == 1 || KC == 2) && 4 * KC % NACC == 0, "bkz instance");
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* ostage = smem + G::CRING;
    float* red = (float*)(ostage + G::OUT_STAGE);
    float* recv = (float*)((uint8_t*)red + G::RED);
    uint64_t* cfull = (uint64_t*)((uint8_t*)recv + G::RECV);
    uint64_t* cempty = cfull + CS;
    uint64_t* rbar = cempty + CS;
    uint64_t* xempty = rbar + 1;                                // x slots: free once their WGMMAs retired
    int32_t* sizes = (int32_t*)(xempty + G::XS);
    int32_t* soff = (int32_t*)((uint8_t*)sizes + G::SIZES);  // this CTA's box offsets (NS KC + 1 entries)
    uint8_t* xring = smem + CS * G::CSLOT;                      // x tile of stage i: slot i % XS

    const int rt = blockIdx.x, ks = SP > 1 ? blockIdx.z : 0;  // ks == %cluster_ctarank: the cluster is (1, 1, SP)
    const int KT = K / 64, NSA = KT / KC;                       // stages over all of K
    const int st0 = SP > 1 ? ks * NSA / SP : 0;                 // this rank's first stage
    const int NS = SP > 1 ? (ks + 1) * NSA / SP - st0 : NSA;    // stages this CTA runs
    if (threadIdx.x == 128 * CWG) {  // the producer: barriers, then stage 0 before any dependent load
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < CS; s++) { mbar_init(cfull + s, 1); mbar_init(cempty + s, 4); }  // one arrive per warp
        for (int s = 0; s < G::XS; s++) mbar_init(xempty + s, 1);
        if (SP > 1) {  // the last rank's: completes once every byte the other ranks push into it has landed
            mbar_init(rbar, 1);
            mbar_expect_tx(rbar, (uint32_t)(ks == SP - 1 ? (SP - 1) * G::UNITS * G::UNIT_FLOATS * 4 : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // stage 0: KC raw-box sizes from the first box (an upper bound on its packed boxes; the buffer is padded);
        // its box sizes and the arrive follow once the offsets are in shared memory
        {
        bkz_expect_tx(cfull, KC * 8192 + G::XB);
        bk_bulk_g2s(smem, wz + first.o0[rt * SP + ks], KC * 8192, cfull);
#pragma unroll
        for (int j = 0; j < KC; j++) tma_2d(xring + j * BN * 128, &tx, (st0 * KC + j) * 64, 0, cfull);
        }
    }
    {   // the CTA's box offsets, once, into shared memory
        const int32_t* boff = off + ((size_t)rt * KT + (size_t)st0 * KC);
        for (int e = threadIdx.x; e <= NS * KC; e += blockDim.x) soff[e] = boff[e];
    }
    __syncthreads();
    
    if (SP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if (threadIdx.x >= 128 * CWG) {
        if (threadIdx.x == 128 * CWG) {
            for (int i = PRE ? (NS < (CS < PRE ? CS : PRE) ? NS : (CS < PRE ? CS : PRE)) : 0; i < NS; i++) {
                const int s = i % CS;
                if (i >= CS) mbar_wait(cempty + s, ((i / CS) - 1) & 1);
                const int xs = i % G::XS;
                if (i >= G::XS) mbar_wait(xempty + xs, ((i / G::XS) - 1) & 1);
                uint8_t* cst = smem + s * G::CSLOT;
                const int kb = i;
                const int32_t o0 = soff[kb * KC];
#pragma unroll
                for (int j = 0; j < KC; j++) sizes[s * KC + j] = soff[kb * KC + j + 1] - soff[kb * KC + j];
                const uint32_t bytes = (uint32_t)(soff[kb * KC + KC] - o0);
                if (!PRE && i == 0) {  // issued at entry: its sizes are written, now the arrive
                    mbar_arrive(cfull);
                    continue;
                }
                mbar_expect_tx(cfull + s, bytes + G::XB);
                bk_bulk_g2s(cst, wz + o0, bytes, cfull + s);
#pragma unroll
                for (int j = 0; j < KC; j++) tma_2d(xring + xs * G::XB + j * BN * 128, &tx, ((st0 + i) * KC + j) * 64, 0, cfull + s);
            }
        }
        return;
    }
    const int g = threadIdx.x / 128, t = threadIdx.x % 128;
    float accs[NACC][BN / 2];
#pragma unroll
    for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < BN / 2; i++) accs[a][i] = 0.f;
    uint32_t frag[2][KC * 16];  // double-buffered A fragments: stage i decodes into frag[i % 2]
    {
        // lean stage loop (LEAN 1: per-warpgroup instances, LEAN 2: one copy): uniform slot / phase / x-slot counters
        // stepped by CWG (CS % CWG == 0), 32-bit shared addresses, pinned per-thread box offsets.
        const uint32_t a_ring = smem_u32(smem), a_cfull = smem_u32(cfull), a_cempty = smem_u32(cempty);
        const uint32_t a_xempty = smem_u32(xempty), a_sizes = smem_u32(sizes);
        const uint32_t dlo0 = (uint32_t)gmma_desc(xring);  // descriptor low word of x slot 0 (high word 0x40000040)
        const uint32_t o_hdr = bkl_pin((uint32_t)((t / 32) * 16 + (t % 32) / 4)), o_s = bkl_pin(64u + 32u * (uint32_t)t);
        const uint32_t o_n = bkl_pin(64u + 4096u + 16u * (uint32_t)t), o_raw = bkl_pin(6208u + 4u * (uint32_t)(t % 4));
        const uint32_t o_rawbox = bkl_pin(64u * (uint32_t)t);
        auto run = [&](const int GG) {
            int cs = GG, cph = 0, xsl = GG, xprev = 0;
            auto stage = [&](int i, uint32_t* f) {
                bkl_wait(a_cfull + 8u * (uint32_t)cs, (uint32_t)cph);
                const uint32_t cst = a_ring + (uint32_t)cs * (uint32_t)G::CSLOT;
                int sz[KC];
                {
                    const uint2 v = bkl_v2(a_sizes + 8u * (uint32_t)cs);
                    sz[0] = (int)v.x;
                    sz[1] = (int)v.y;
                }
                {  // both boxes' loads first (dev/patch_bkz_fuse2.py)
                    bkz_decode2_a(cst, sz[0], sz[1], f, o_hdr, o_s, o_n, o_raw, o_rawbox);
                }
                fence_frag<KC * 16>(f);
                // the weight slot is decoded into registers: free it now (one arrive per warp)
                __syncwarp();
                if (t % 32 == 0 && i + CS < NS) bkl_arrive(a_cempty + 8u * (uint32_t)cs);
                // The previous stage's WGMMAs (issued before this decode, far shorter than it) are done: free its x slot.
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                if (i >= CWG && t == 0 && i - CWG + G::XS < NS) bkl_arrive(a_xempty + 8u * (uint32_t)xprev);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                const uint32_t dlo = dlo0 + (((uint32_t)xsl * (uint32_t)G::XB) >> 4);
    #pragma unroll
                for (int j = 0; j < KC; j++) {
    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const uint64_t db = ((uint64_t)0x40000040u << 32) | (uint64_t)(dlo + (uint32_t)((j * BN * 128) >> 4) + 2u * k);
                        wgmma_rs(accs[(j * 4 + k) % NACC], f + 16 * j + 4 * k, db, 1);
                    }
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                xprev = xsl;
                cs += CWG;
                if (cs >= CS) { cs -= CS; cph ^= 1; }
                xsl += CWG;
                if (xsl >= G::XS) xsl -= G::XS;
            };
            int i = GG;
            for (; i + CWG < NS; i += 2 * CWG) {
                stage(i, frag[0]);
                fence_frag<KC * 16>(frag[1]);
                stage(i + CWG, frag[1]);
                fence_frag<KC * 16>(frag[0]);
            }
            if (i < NS) stage(i, frag[0]);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        };
        {  // warp-uniform by broadcast (CUTLASS's canonical_warp_group_idx idiom)
            run(__shfl_sync(0xFFFFFFFFu, g, 0));
        }
    }
    fence_frag<KC * 16>(frag[0]);
    fence_frag<KC * 16>(frag[1]);
#pragma unroll
    for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
    float* acc = accs[0];
#pragma unroll
    for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int q = 0; q < BN / 2; q++) acc[q] += accs[a][q];
    if (CWG > 1) {  // the other warpgroups' partials into warpgroup 0 ([warpgroup - 1][q][thread]: conflict-free)
        if (g > 0) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) red[((g - 1) * (BN / 2) + q) * 128 + t] = acc[q];
        }
        asm volatile("bar.sync 2, %0;" :: "r"(128 * CWG) : "memory");
        if (g > 0) return;
        for (int p = 0; p < CWG - 1; p++) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) acc[q] += red[(p * (BN / 2) + q) * 128 + t];
        }
    }
    const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
    const int unit = w;
    if (SP > 1) {
        // Split-K through DSMEM: every rank but the last pushes its FP32 accumulators into the last rank's receive
        // buffer (st.async, completing on its rbar by byte count) and is done; the last rank (the most stages when
        // the split is uneven) adds them and stores every column, so no exchange follows its own loop.
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        constexpr int q = SP - 1;
        if (ks != q) {
            const int slot = ks * G::UNITS + unit;
            const uint32_t rdst = bg_mapa(recv + slot * G::UNIT_FLOATS + l * 4, q), rb = bg_mapa(rbar, q);
#pragma unroll
            for (int j4 = 0; j4 < BN / 8; j4++)
                bg_st_async4(rdst + j4 * 512, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            return;
        }
        bg_wait_cluster(rbar, 0);
        {
            for (int p = 0; p < SP - 1; p++) {
                const float* src = recv + (p * G::UNITS + unit) * G::UNIT_FLOATS + l * 4;
#pragma unroll
                for (int j4 = 0; j4 < BN / 8; j4++) {
                    const float4 v = *(const float4*)(src + j4 * 128);
                    acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
                }
            }
        }
    }
    // acc[4j + q] (warp w, lane l): W row 16 w + l / 4 (+8 for q >= 2) = output column, token 8 j + 2 (l % 4) + (q & 1).
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            *(__nv_bfloat16*)(ostage + (8 * j + 2 * (l % 4) + (q & 1)) * G::OP + (16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                __float2bfloat16(acc[4 * j + q]);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int col0 = rt * 64;
#pragma unroll 4
    for (int e = threadIdx.x; e < BN * 8; e += 128) {
        const int tok = e / 8, ch = e % 8;
        if (tok < M)
            *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(ostage + tok * G::OP + ch * 16);
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}

// host launcher (from BKZ_LAUNCHF: grid (N / 64, 1, SP), cluster (1, 1, SP), the CTAs' first-box offsets as a
// kernel parameter)
void run(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 2304, K = 8192;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 1 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                off.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == Nout, "qkv_gate_m1: operands");
    TORCH_CHECK(first.numel() == (Nout / 64) * SP && first.device().is_cpu() && first.scalar_type() == at::kInt,
                "qkv_gate_m1: first offsets");
    const int smem = BkzShape::smem_bytes(K);
    static bool attr_ = false;
    if (!attr_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    BkzFirst p = {};
    for (int i = 0; i < (Nout / 64) * SP; i++) p.o0[i] = first.data_ptr<int32_t>()[i];
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, BN);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Nout / 64, 1, SP);
    cfg.blockDim = dim3(BkzShape::THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = SP;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (const int32_t*)off.data_ptr(), p, tx,
                                      (__nv_bfloat16*)out.data_ptr(), M, Nout, K));
}

}  // namespace c_qkv_gate_m1

// ===== case qkv_gate_m8: proj_bkz<8, 9, 2, 3, 3, 2, 3, 0, 1> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_qkv_gate_m8 {
constexpr int BN = 8;
constexpr int CS = 9;
constexpr int KC = 2;
constexpr int CWG = 3;
constexpr int SP = 3;
constexpr int NACC = 2;
constexpr int LEAN = 3;
constexpr int PRE = 0;
constexpr int FMT = 1;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t bg_mapa(const void* local, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}
// 16 bytes into another CTA's shared memory, completing on that CTA's mbarrier by byte count (no fence needed).
__device__ __forceinline__ void bg_st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bg_wait_cluster(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
// ---- bulk-fed swapped WGMMA engine ("bk"): see tools/make_bk_variant.py.
__device__ __forceinline__ void bk_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// ---- compressed bulk-fed swapped WGMMA engine ("bkz"), register-A form: see tools/make_bkz_variant.py, tools/bkz.py.
__device__ __forceinline__ uint32_t bkz_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Four BF16 words from four sign/mantissa bytes s and four exponent bytes e: w = sign << 15 | e << 7 | mantissa.
__device__ __forceinline__ void bkz_words(uint32_t s, uint32_t e, uint32_t& w01, uint32_t& w23) {
    const uint32_t lo = bkz_bitsel(e << 7, s, 0x80808080u);  // low bytes: e & 1, mantissa
    const uint32_t hi = bkz_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, e >> 1
    w01 = __byte_perm(lo, hi, 0x5140);
    w23 = __byte_perm(lo, hi, 0x7362);
}
// BKZ2b (dev/patch_bkz2b.py): eight elements' A-fragment words from their low bytes (loA: elements 0-3, loB: 4-7),
// their nibble word nw (bits 0-2 gA, 3 sB, 4-6 gB, 7 sA per byte) and the rows' high-byte bases c4 (bytes C', C', C'', C'').
__device__ __forceinline__ void bkz2b_words(uint32_t loA, uint32_t loB, uint32_t nw, uint32_t c4, uint32_t* f) {
    const uint32_t hiA = c4 + (nw & 0x87878787u);
    const uint32_t hiB = c4 + ((nw >> 4) & 0x07070707u) + ((nw << 4) & 0x80808080u);
    f[0] = __byte_perm(loA, hiA, 0x5140);
    f[1] = __byte_perm(loA, hiA, 0x7362);
    f[2] = __byte_perm(loB, hiB, 0x5140);
    f[3] = __byte_perm(loB, hiB, 0x7362);
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
template <int R> __device__ __forceinline__ void fence_frag(uint32_t* a) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
// ---- lean bkz consumer helpers (dev/patch_bkz_percase.py): 32-bit shared addresses, pinned thread constants
__device__ __forceinline__ uint32_t bkl_pin(uint32_t v) {  // an opaque copy: ptxas keeps it, cannot recompute it
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u8(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint2 bkl_v2(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint4 bkl_v4(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void bkl_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bkl_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// ---- fused two-box decode (dev/patch_bkz_fuse2.py): both boxes' shared loads first, straight-line decode, then the
// rare raw-box / raw-row patches; same output as bkz_decode_frag_a on each box
__device__ __forceinline__ void bkz_words_box_a(uint32_t h0, uint32_t h1, uint4 s0, uint4 s1, uint4 n, uint32_t* f) {
    const uint32_t b4 = __byte_perm(h0, h1, 0x4400);
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const uint32_t nw[4] = {n.x, n.y, n.z, n.w};
    {
#pragma unroll
        for (int q = 0; q < 4; q++) bkz2b_words(sw[2 * q], sw[2 * q + 1], nw[q], b4, f + 4 * q);
    }
}
__device__ __forceinline__ void bkz_patch_a(uint32_t cbox, int size, uint32_t h0, uint32_t h1, uint32_t* f,
                                            uint32_t o_raw, uint32_t o_rawbox) {
    if (size == 8192) {  // raw box: the fragments verbatim
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 v = bkl_v4(cbox + o_rawbox + 16 * j);
            f[4 * j] = v.x; f[4 * j + 1] = v.y; f[4 * j + 2] = v.z; f[4 * j + 3] = v.w;
        }
        return;
    }
    if (h0 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h0 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q] = bkl_u32(rr + 32 * q); f[4 * q + 2] = bkl_u32(rr + 32 * q + 16); }
    }
    if (h1 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h1 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q + 1] = bkl_u32(rr + 32 * q); f[4 * q + 3] = bkl_u32(rr + 32 * q + 16); }
    }
}
__device__ __forceinline__ void bkz_decode2_a(uint32_t c0, int sz0, int sz1, uint32_t* f, uint32_t o_hdr, uint32_t o_s,
                                              uint32_t o_n, uint32_t o_raw, uint32_t o_rawbox) {
    const uint32_t c1 = c0 + (uint32_t)sz0;
    const uint32_t h00 = bkl_u8(c0 + o_hdr), h01 = bkl_u8(c0 + o_hdr + 8);
    const uint32_t h10 = bkl_u8(c1 + o_hdr), h11 = bkl_u8(c1 + o_hdr + 8);
    const uint4 s00 = bkl_v4(c0 + o_s), s01 = bkl_v4(c0 + o_s + 16), n0 = bkl_v4(c0 + o_n);
    const uint4 s10 = bkl_v4(c1 + o_s), s11 = bkl_v4(c1 + o_s + 16), n1 = bkl_v4(c1 + o_n);
    bkz_words_box_a(h00, h01, s00, s01, n0, f);
    bkz_words_box_a(h10, h11, s10, s11, n1, f + 16);
    if (sz0 != 6208) bkz_patch_a(c0, sz0, h00, h01, f, o_raw, o_rawbox);  // warpgroup-uniform branch (box sizes)
    if (sz1 != 6208) bkz_patch_a(c1, sz1, h10, h11, f + 16, o_raw, o_rawbox);
}
// the largest x ring (cs .. xs slots) that fits beside the weight ring and the rest of shared memory
__host__ __device__ constexpr int bkz_xs_fit(int cs, int fixed, int xb, int xs) {
    return fixed + xs * (xb + 8) <= 227 * 1024 || xs <= cs ? xs : bkz_xs_fit(cs, fixed, xb, xs - 1);
}
struct BkzShape {
    static constexpr int UNITS = 4;                           // 16-row x BN units (one per consumer warp), all owned by rank SP - 1
    static constexpr int UNIT_FLOATS = 16 * BN;
    static constexpr int RECV = SP > 1 ? (SP - 1) * UNITS * UNIT_FLOATS * 4 : 0;
    static constexpr int CB = KC * 8192;                      // compressed capacity per stage (a raw box is 8 KB)
    static constexpr int XB = KC * BN * 128;                  // x per stage
    static constexpr int CSLOT = CB;                          // weight slot: freed once decoded
    static constexpr int OP_ = 128 + 16;
    static constexpr int REST = ((BN * OP_ + 1023) / 1024) * 1024 + (CWG - 1) * 128 * (BN / 2) * 4 +
                                (SP > 1 ? (SP - 1) * 4 * 16 * BN * 4 : 0) + (2 * CS + 1) * 8 +
                                ((CS * KC * 4 + 7) / 8) * 8 + 520;  // the rest of smem_bytes at K = 8192
    static constexpr int XS = bkz_xs_fit(CS, CS * CB + REST, XB, CS + CWG);  // x slots: held until their WGMMAs retire
    static constexpr int CRING = CS * CSLOT + XS * XB;
    static constexpr int OP = 128 + 16;                       // staged BF16 token row pitch (64 columns + 16 bytes)
    static constexpr int OUT_STAGE = ((BN * OP + 1023) / 1024) * 1024;
    static constexpr int THREADS = 128 * CWG + 32;
    static constexpr int RED = (CWG - 1) * 128 * (BN / 2) * 4;  // the other warpgroups' FP32 partials
    static constexpr int SIZES = ((CS * KC * 4 + 7) / 8) * 8;  // int32 box sizes per slot (producer-written)
    static __host__ __device__ constexpr int smem_bytes(int K) {
        return CRING + OUT_STAGE + RED + RECV + (2 * CS + 1 + XS) * 8 + SIZES + ((K / 64 + 1) * 4 + 7) / 8 * 8;
    }
};
// Threads 0..128 CWG - 1: the consumer warpgroups (W rows 64 rt.., BN tokens; warpgroup g runs stages g, g + CWG, ...);
// the last warp: the producer (one thread issues).
struct BkzFirst { int32_t o0[160]; };
// per CTA (rt SP + ks): byte offset of its first box (prepare)
struct BkzPre { int32_t o[160 * 37]; };
__device__ __forceinline__ void bkz_expect_tx(uint64_t* bar, uint32_t bytes) {  // expect bytes, no arrive
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

__global__ void __launch_bounds__(128 * CWG + 32, 1) kern(const uint8_t* __restrict__ wz, const int32_t* __restrict__ off,
                                                              const __grid_constant__ BkzFirst first,
                                                              const __grid_constant__ CUtensorMap tx,
                                                              __nv_bfloat16* __restrict__ out, int M, int Nout, int K) {
    using G = BkzShape;
    static_assert(CS % CWG == 0 && CS >= 2 * CWG, "a ring slot must always belong to one consumer warpgroup (phase order)");
    static_assert(CWG >= 1 && CWG <= 4 && (KC == 1 || KC == 2) && 4 * KC % NACC == 0, "bkz instance");
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* ostage = smem + G::CRING;
    float* red = (float*)(ostage + G::OUT_STAGE);
    float* recv = (float*)((uint8_t*)red + G::RED);
    uint64_t* cfull = (uint64_t*)((uint8_t*)recv + G::RECV);
    uint64_t* cempty = cfull + CS;
    uint64_t* rbar = cempty + CS;
    uint64_t* xempty = rbar + 1;                                // x slots: free once their WGMMAs retired
    int32_t* sizes = (int32_t*)(xempty + G::XS);
    int32_t* soff = (int32_t*)((uint8_t*)sizes + G::SIZES);  // this CTA's box offsets (NS KC + 1 entries)
    uint8_t* xring = smem + CS * G::CSLOT;                      // x tile of stage i: slot i % XS

    const int rt = blockIdx.x, ks = SP > 1 ? blockIdx.z : 0;  // ks == %cluster_ctarank: the cluster is (1, 1, SP)
    const int KT = K / 64, NSA = KT / KC;                       // stages over all of K
    const int st0 = SP > 1 ? ks * NSA / SP : 0;                 // this rank's first stage
    const int NS = SP > 1 ? (ks + 1) * NSA / SP - st0 : NSA;    // stages this CTA runs
    if (threadIdx.x == 128 * CWG) {  // the producer: barriers, then stage 0 before any dependent load
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < CS; s++) { mbar_init(cfull + s, 1); mbar_init(cempty + s, 4); }  // one arrive per warp
        for (int s = 0; s < G::XS; s++) mbar_init(xempty + s, 1);
        if (SP > 1) {  // the last rank's: completes once every byte the other ranks push into it has landed
            mbar_init(rbar, 1);
            mbar_expect_tx(rbar, (uint32_t)(ks == SP - 1 ? (SP - 1) * G::UNITS * G::UNIT_FLOATS * 4 : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // stage 0: KC raw-box sizes from the first box (an upper bound on its packed boxes; the buffer is padded);
        // its box sizes and the arrive follow once the offsets are in shared memory
        {
        bkz_expect_tx(cfull, KC * 8192 + G::XB);
        bk_bulk_g2s(smem, wz + first.o0[rt * SP + ks], KC * 8192, cfull);
#pragma unroll
        for (int j = 0; j < KC; j++) tma_2d(xring + j * BN * 128, &tx, (st0 * KC + j) * 64, 0, cfull);
        }
    }
    {   // the CTA's box offsets, once, into shared memory
        const int32_t* boff = off + ((size_t)rt * KT + (size_t)st0 * KC);
        for (int e = threadIdx.x; e <= NS * KC; e += blockDim.x) soff[e] = boff[e];
    }
    __syncthreads();
    
    if (SP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if (threadIdx.x >= 128 * CWG) {
        if (threadIdx.x == 128 * CWG) {
            for (int i = PRE ? (NS < (CS < PRE ? CS : PRE) ? NS : (CS < PRE ? CS : PRE)) : 0; i < NS; i++) {
                const int s = i % CS;
                if (i >= CS) mbar_wait(cempty + s, ((i / CS) - 1) & 1);
                const int xs = i % G::XS;
                if (i >= G::XS) mbar_wait(xempty + xs, ((i / G::XS) - 1) & 1);
                uint8_t* cst = smem + s * G::CSLOT;
                const int kb = i;
                const int32_t o0 = soff[kb * KC];
#pragma unroll
                for (int j = 0; j < KC; j++) sizes[s * KC + j] = soff[kb * KC + j + 1] - soff[kb * KC + j];
                const uint32_t bytes = (uint32_t)(soff[kb * KC + KC] - o0);
                if (!PRE && i == 0) {  // issued at entry: its sizes are written, now the arrive
                    mbar_arrive(cfull);
                    continue;
                }
                mbar_expect_tx(cfull + s, bytes + G::XB);
                bk_bulk_g2s(cst, wz + o0, bytes, cfull + s);
#pragma unroll
                for (int j = 0; j < KC; j++) tma_2d(xring + xs * G::XB + j * BN * 128, &tx, ((st0 + i) * KC + j) * 64, 0, cfull + s);
            }
        }
        return;
    }
    const int g = threadIdx.x / 128, t = threadIdx.x % 128;
    float accs[NACC][BN / 2];
#pragma unroll
    for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < BN / 2; i++) accs[a][i] = 0.f;
    uint32_t frag[2][KC * 16];  // double-buffered A fragments: stage i decodes into frag[i % 2]
    {
        // lean stage loop (LEAN 1: per-warpgroup instances, LEAN 2: one copy): uniform slot / phase / x-slot counters
        // stepped by CWG (CS % CWG == 0), 32-bit shared addresses, pinned per-thread box offsets.
        const uint32_t a_ring = smem_u32(smem), a_cfull = smem_u32(cfull), a_cempty = smem_u32(cempty);
        const uint32_t a_xempty = smem_u32(xempty), a_sizes = smem_u32(sizes);
        const uint32_t dlo0 = (uint32_t)gmma_desc(xring);  // descriptor low word of x slot 0 (high word 0x40000040)
        const uint32_t o_hdr = bkl_pin((uint32_t)((t / 32) * 16 + (t % 32) / 4)), o_s = bkl_pin(64u + 32u * (uint32_t)t);
        const uint32_t o_n = bkl_pin(64u + 4096u + 16u * (uint32_t)t), o_raw = bkl_pin(6208u + 4u * (uint32_t)(t % 4));
        const uint32_t o_rawbox = bkl_pin(64u * (uint32_t)t);
        auto run = [&](const int GG) {
            int cs = GG, cph = 0, xsl = GG, xprev = 0;
            auto stage = [&](int i, uint32_t* f) {
                bkl_wait(a_cfull + 8u * (uint32_t)cs, (uint32_t)cph);
                const uint32_t cst = a_ring + (uint32_t)cs * (uint32_t)G::CSLOT;
                int sz[KC];
                {
                    const uint2 v = bkl_v2(a_sizes + 8u * (uint32_t)cs);
                    sz[0] = (int)v.x;
                    sz[1] = (int)v.y;
                }
                {  // both boxes' loads first (dev/patch_bkz_fuse2.py)
                    bkz_decode2_a(cst, sz[0], sz[1], f, o_hdr, o_s, o_n, o_raw, o_rawbox);
                }
                fence_frag<KC * 16>(f);
                // the weight slot is decoded into registers: free it now (one arrive per warp)
                __syncwarp();
                if (t % 32 == 0 && i + CS < NS) bkl_arrive(a_cempty + 8u * (uint32_t)cs);
                // The previous stage's WGMMAs (issued before this decode, far shorter than it) are done: free its x slot.
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                if (i >= CWG && t == 0 && i - CWG + G::XS < NS) bkl_arrive(a_xempty + 8u * (uint32_t)xprev);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                const uint32_t dlo = dlo0 + (((uint32_t)xsl * (uint32_t)G::XB) >> 4);
    #pragma unroll
                for (int j = 0; j < KC; j++) {
    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const uint64_t db = ((uint64_t)0x40000040u << 32) | (uint64_t)(dlo + (uint32_t)((j * BN * 128) >> 4) + 2u * k);
                        wgmma_rs(accs[(j * 4 + k) % NACC], f + 16 * j + 4 * k, db, 1);
                    }
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                xprev = xsl;
                cs += CWG;
                if (cs >= CS) { cs -= CS; cph ^= 1; }
                xsl += CWG;
                if (xsl >= G::XS) xsl -= G::XS;
            };
            int i = GG;
            for (; i + CWG < NS; i += 2 * CWG) {
                stage(i, frag[0]);
                fence_frag<KC * 16>(frag[1]);
                stage(i + CWG, frag[1]);
                fence_frag<KC * 16>(frag[0]);
            }
            if (i < NS) stage(i, frag[0]);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        };
        {  // warp-uniform by broadcast (CUTLASS's canonical_warp_group_idx idiom)
            run(__shfl_sync(0xFFFFFFFFu, g, 0));
        }
    }
    fence_frag<KC * 16>(frag[0]);
    fence_frag<KC * 16>(frag[1]);
#pragma unroll
    for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
    float* acc = accs[0];
#pragma unroll
    for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int q = 0; q < BN / 2; q++) acc[q] += accs[a][q];
    if (CWG > 1) {  // the other warpgroups' partials into warpgroup 0 ([warpgroup - 1][q][thread]: conflict-free)
        if (g > 0) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) red[((g - 1) * (BN / 2) + q) * 128 + t] = acc[q];
        }
        asm volatile("bar.sync 2, %0;" :: "r"(128 * CWG) : "memory");
        if (g > 0) return;
        for (int p = 0; p < CWG - 1; p++) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) acc[q] += red[(p * (BN / 2) + q) * 128 + t];
        }
    }
    const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
    const int unit = w;
    if (SP > 1) {
        // Split-K through DSMEM: every rank but the last pushes its FP32 accumulators into the last rank's receive
        // buffer (st.async, completing on its rbar by byte count) and is done; the last rank (the most stages when
        // the split is uneven) adds them and stores every column, so no exchange follows its own loop.
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        constexpr int q = SP - 1;
        if (ks != q) {
            const int slot = ks * G::UNITS + unit;
            const uint32_t rdst = bg_mapa(recv + slot * G::UNIT_FLOATS + l * 4, q), rb = bg_mapa(rbar, q);
#pragma unroll
            for (int j4 = 0; j4 < BN / 8; j4++)
                bg_st_async4(rdst + j4 * 512, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            return;
        }
        bg_wait_cluster(rbar, 0);
        {
            for (int p = 0; p < SP - 1; p++) {
                const float* src = recv + (p * G::UNITS + unit) * G::UNIT_FLOATS + l * 4;
#pragma unroll
                for (int j4 = 0; j4 < BN / 8; j4++) {
                    const float4 v = *(const float4*)(src + j4 * 128);
                    acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
                }
            }
        }
    }
    // acc[4j + q] (warp w, lane l): W row 16 w + l / 4 (+8 for q >= 2) = output column, token 8 j + 2 (l % 4) + (q & 1).
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            *(__nv_bfloat16*)(ostage + (8 * j + 2 * (l % 4) + (q & 1)) * G::OP + (16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                __float2bfloat16(acc[4 * j + q]);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int col0 = rt * 64;
#pragma unroll 4
    for (int e = threadIdx.x; e < BN * 8; e += 128) {
        const int tok = e / 8, ch = e % 8;
        if (tok < M)
            *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(ostage + tok * G::OP + ch * 16);
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}

// host launcher (from BKZ_LAUNCHF: grid (N / 64, 1, SP), cluster (1, 1, SP), the CTAs' first-box offsets as a
// kernel parameter)
void run(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 2304, K = 8192;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 8 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                off.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == Nout, "qkv_gate_m8: operands");
    TORCH_CHECK(first.numel() == (Nout / 64) * SP && first.device().is_cpu() && first.scalar_type() == at::kInt,
                "qkv_gate_m8: first offsets");
    const int smem = BkzShape::smem_bytes(K);
    static bool attr_ = false;
    if (!attr_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    BkzFirst p = {};
    for (int i = 0; i < (Nout / 64) * SP; i++) p.o0[i] = first.data_ptr<int32_t>()[i];
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, BN);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Nout / 64, 1, SP);
    cfg.blockDim = dim3(BkzShape::THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = SP;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (const int32_t*)off.data_ptr(), p, tx,
                                      (__nv_bfloat16*)out.data_ptr(), M, Nout, K));
}

}  // namespace c_qkv_gate_m8

// ===== case qkv_gate_m16: proj_bkz<16, 9, 2, 3, 3, 2, 3, 0, 1> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_qkv_gate_m16 {
constexpr int BN = 16;
constexpr int CS = 9;
constexpr int KC = 2;
constexpr int CWG = 3;
constexpr int SP = 3;
constexpr int NACC = 2;
constexpr int LEAN = 3;
constexpr int PRE = 0;
constexpr int FMT = 1;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t bg_mapa(const void* local, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}
// 16 bytes into another CTA's shared memory, completing on that CTA's mbarrier by byte count (no fence needed).
__device__ __forceinline__ void bg_st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bg_wait_cluster(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
// ---- bulk-fed swapped WGMMA engine ("bk"): see tools/make_bk_variant.py.
__device__ __forceinline__ void bk_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// ---- compressed bulk-fed swapped WGMMA engine ("bkz"), register-A form: see tools/make_bkz_variant.py, tools/bkz.py.
__device__ __forceinline__ uint32_t bkz_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Four BF16 words from four sign/mantissa bytes s and four exponent bytes e: w = sign << 15 | e << 7 | mantissa.
__device__ __forceinline__ void bkz_words(uint32_t s, uint32_t e, uint32_t& w01, uint32_t& w23) {
    const uint32_t lo = bkz_bitsel(e << 7, s, 0x80808080u);  // low bytes: e & 1, mantissa
    const uint32_t hi = bkz_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, e >> 1
    w01 = __byte_perm(lo, hi, 0x5140);
    w23 = __byte_perm(lo, hi, 0x7362);
}
// BKZ2b (dev/patch_bkz2b.py): eight elements' A-fragment words from their low bytes (loA: elements 0-3, loB: 4-7),
// their nibble word nw (bits 0-2 gA, 3 sB, 4-6 gB, 7 sA per byte) and the rows' high-byte bases c4 (bytes C', C', C'', C'').
__device__ __forceinline__ void bkz2b_words(uint32_t loA, uint32_t loB, uint32_t nw, uint32_t c4, uint32_t* f) {
    const uint32_t hiA = c4 + (nw & 0x87878787u);
    const uint32_t hiB = c4 + ((nw >> 4) & 0x07070707u) + ((nw << 4) & 0x80808080u);
    f[0] = __byte_perm(loA, hiA, 0x5140);
    f[1] = __byte_perm(loA, hiA, 0x7362);
    f[2] = __byte_perm(loB, hiB, 0x5140);
    f[3] = __byte_perm(loB, hiB, 0x7362);
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %13, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
template <int R> __device__ __forceinline__ void fence_frag(uint32_t* a) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
// ---- lean bkz consumer helpers (dev/patch_bkz_percase.py): 32-bit shared addresses, pinned thread constants
__device__ __forceinline__ uint32_t bkl_pin(uint32_t v) {  // an opaque copy: ptxas keeps it, cannot recompute it
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u8(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint2 bkl_v2(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint4 bkl_v4(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void bkl_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bkl_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// ---- fused two-box decode (dev/patch_bkz_fuse2.py): both boxes' shared loads first, straight-line decode, then the
// rare raw-box / raw-row patches; same output as bkz_decode_frag_a on each box
__device__ __forceinline__ void bkz_words_box_a(uint32_t h0, uint32_t h1, uint4 s0, uint4 s1, uint4 n, uint32_t* f) {
    const uint32_t b4 = __byte_perm(h0, h1, 0x4400);
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const uint32_t nw[4] = {n.x, n.y, n.z, n.w};
    {
#pragma unroll
        for (int q = 0; q < 4; q++) bkz2b_words(sw[2 * q], sw[2 * q + 1], nw[q], b4, f + 4 * q);
    }
}
__device__ __forceinline__ void bkz_patch_a(uint32_t cbox, int size, uint32_t h0, uint32_t h1, uint32_t* f,
                                            uint32_t o_raw, uint32_t o_rawbox) {
    if (size == 8192) {  // raw box: the fragments verbatim
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 v = bkl_v4(cbox + o_rawbox + 16 * j);
            f[4 * j] = v.x; f[4 * j + 1] = v.y; f[4 * j + 2] = v.z; f[4 * j + 3] = v.w;
        }
        return;
    }
    if (h0 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h0 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q] = bkl_u32(rr + 32 * q); f[4 * q + 2] = bkl_u32(rr + 32 * q + 16); }
    }
    if (h1 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h1 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q + 1] = bkl_u32(rr + 32 * q); f[4 * q + 3] = bkl_u32(rr + 32 * q + 16); }
    }
}
__device__ __forceinline__ void bkz_decode2_a(uint32_t c0, int sz0, int sz1, uint32_t* f, uint32_t o_hdr, uint32_t o_s,
                                              uint32_t o_n, uint32_t o_raw, uint32_t o_rawbox) {
    const uint32_t c1 = c0 + (uint32_t)sz0;
    const uint32_t h00 = bkl_u8(c0 + o_hdr), h01 = bkl_u8(c0 + o_hdr + 8);
    const uint32_t h10 = bkl_u8(c1 + o_hdr), h11 = bkl_u8(c1 + o_hdr + 8);
    const uint4 s00 = bkl_v4(c0 + o_s), s01 = bkl_v4(c0 + o_s + 16), n0 = bkl_v4(c0 + o_n);
    const uint4 s10 = bkl_v4(c1 + o_s), s11 = bkl_v4(c1 + o_s + 16), n1 = bkl_v4(c1 + o_n);
    bkz_words_box_a(h00, h01, s00, s01, n0, f);
    bkz_words_box_a(h10, h11, s10, s11, n1, f + 16);
    if (sz0 != 6208) bkz_patch_a(c0, sz0, h00, h01, f, o_raw, o_rawbox);  // warpgroup-uniform branch (box sizes)
    if (sz1 != 6208) bkz_patch_a(c1, sz1, h10, h11, f + 16, o_raw, o_rawbox);
}
// the largest x ring (cs .. xs slots) that fits beside the weight ring and the rest of shared memory
__host__ __device__ constexpr int bkz_xs_fit(int cs, int fixed, int xb, int xs) {
    return fixed + xs * (xb + 8) <= 227 * 1024 || xs <= cs ? xs : bkz_xs_fit(cs, fixed, xb, xs - 1);
}
struct BkzShape {
    static constexpr int UNITS = 4;                           // 16-row x BN units (one per consumer warp), all owned by rank SP - 1
    static constexpr int UNIT_FLOATS = 16 * BN;
    static constexpr int RECV = SP > 1 ? (SP - 1) * UNITS * UNIT_FLOATS * 4 : 0;
    static constexpr int CB = KC * 8192;                      // compressed capacity per stage (a raw box is 8 KB)
    static constexpr int XB = KC * BN * 128;                  // x per stage
    static constexpr int CSLOT = CB;                          // weight slot: freed once decoded
    static constexpr int OP_ = 128 + 16;
    static constexpr int REST = ((BN * OP_ + 1023) / 1024) * 1024 + (CWG - 1) * 128 * (BN / 2) * 4 +
                                (SP > 1 ? (SP - 1) * 4 * 16 * BN * 4 : 0) + (2 * CS + 1) * 8 +
                                ((CS * KC * 4 + 7) / 8) * 8 + 520;  // the rest of smem_bytes at K = 8192
    static constexpr int XS = bkz_xs_fit(CS, CS * CB + REST, XB, CS + CWG);  // x slots: held until their WGMMAs retire
    static constexpr int CRING = CS * CSLOT + XS * XB;
    static constexpr int OP = 128 + 16;                       // staged BF16 token row pitch (64 columns + 16 bytes)
    static constexpr int OUT_STAGE = ((BN * OP + 1023) / 1024) * 1024;
    static constexpr int THREADS = 128 * CWG + 32;
    static constexpr int RED = (CWG - 1) * 128 * (BN / 2) * 4;  // the other warpgroups' FP32 partials
    static constexpr int SIZES = ((CS * KC * 4 + 7) / 8) * 8;  // int32 box sizes per slot (producer-written)
    static __host__ __device__ constexpr int smem_bytes(int K) {
        return CRING + OUT_STAGE + RED + RECV + (2 * CS + 1 + XS) * 8 + SIZES + ((K / 64 + 1) * 4 + 7) / 8 * 8;
    }
};
// Threads 0..128 CWG - 1: the consumer warpgroups (W rows 64 rt.., BN tokens; warpgroup g runs stages g, g + CWG, ...);
// the last warp: the producer (one thread issues).
struct BkzFirst { int32_t o0[160]; };
// per CTA (rt SP + ks): byte offset of its first box (prepare)
struct BkzPre { int32_t o[160 * 37]; };
__device__ __forceinline__ void bkz_expect_tx(uint64_t* bar, uint32_t bytes) {  // expect bytes, no arrive
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

__global__ void __launch_bounds__(128 * CWG + 32, 1) kern(const uint8_t* __restrict__ wz, const int32_t* __restrict__ off,
                                                              const __grid_constant__ BkzFirst first,
                                                              const __grid_constant__ CUtensorMap tx,
                                                              __nv_bfloat16* __restrict__ out, int M, int Nout, int K) {
    using G = BkzShape;
    static_assert(CS % CWG == 0 && CS >= 2 * CWG, "a ring slot must always belong to one consumer warpgroup (phase order)");
    static_assert(CWG >= 1 && CWG <= 4 && (KC == 1 || KC == 2) && 4 * KC % NACC == 0, "bkz instance");
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* ostage = smem + G::CRING;
    float* red = (float*)(ostage + G::OUT_STAGE);
    float* recv = (float*)((uint8_t*)red + G::RED);
    uint64_t* cfull = (uint64_t*)((uint8_t*)recv + G::RECV);
    uint64_t* cempty = cfull + CS;
    uint64_t* rbar = cempty + CS;
    uint64_t* xempty = rbar + 1;                                // x slots: free once their WGMMAs retired
    int32_t* sizes = (int32_t*)(xempty + G::XS);
    int32_t* soff = (int32_t*)((uint8_t*)sizes + G::SIZES);  // this CTA's box offsets (NS KC + 1 entries)
    uint8_t* xring = smem + CS * G::CSLOT;                      // x tile of stage i: slot i % XS

    const int rt = blockIdx.x, ks = SP > 1 ? blockIdx.z : 0;  // ks == %cluster_ctarank: the cluster is (1, 1, SP)
    const int KT = K / 64, NSA = KT / KC;                       // stages over all of K
    const int st0 = SP > 1 ? ks * NSA / SP : 0;                 // this rank's first stage
    const int NS = SP > 1 ? (ks + 1) * NSA / SP - st0 : NSA;    // stages this CTA runs
    if (threadIdx.x == 128 * CWG) {  // the producer: barriers, then stage 0 before any dependent load
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < CS; s++) { mbar_init(cfull + s, 1); mbar_init(cempty + s, 4); }  // one arrive per warp
        for (int s = 0; s < G::XS; s++) mbar_init(xempty + s, 1);
        if (SP > 1) {  // the last rank's: completes once every byte the other ranks push into it has landed
            mbar_init(rbar, 1);
            mbar_expect_tx(rbar, (uint32_t)(ks == SP - 1 ? (SP - 1) * G::UNITS * G::UNIT_FLOATS * 4 : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // stage 0: KC raw-box sizes from the first box (an upper bound on its packed boxes; the buffer is padded);
        // its box sizes and the arrive follow once the offsets are in shared memory
        {
        bkz_expect_tx(cfull, KC * 8192 + G::XB);
        bk_bulk_g2s(smem, wz + first.o0[rt * SP + ks], KC * 8192, cfull);
#pragma unroll
        for (int j = 0; j < KC; j++) tma_2d(xring + j * BN * 128, &tx, (st0 * KC + j) * 64, 0, cfull);
        }
    }
    {   // the CTA's box offsets, once, into shared memory
        const int32_t* boff = off + ((size_t)rt * KT + (size_t)st0 * KC);
        for (int e = threadIdx.x; e <= NS * KC; e += blockDim.x) soff[e] = boff[e];
    }
    __syncthreads();
    
    if (SP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if (threadIdx.x >= 128 * CWG) {
        if (threadIdx.x == 128 * CWG) {
            for (int i = PRE ? (NS < (CS < PRE ? CS : PRE) ? NS : (CS < PRE ? CS : PRE)) : 0; i < NS; i++) {
                const int s = i % CS;
                if (i >= CS) mbar_wait(cempty + s, ((i / CS) - 1) & 1);
                const int xs = i % G::XS;
                if (i >= G::XS) mbar_wait(xempty + xs, ((i / G::XS) - 1) & 1);
                uint8_t* cst = smem + s * G::CSLOT;
                const int kb = i;
                const int32_t o0 = soff[kb * KC];
#pragma unroll
                for (int j = 0; j < KC; j++) sizes[s * KC + j] = soff[kb * KC + j + 1] - soff[kb * KC + j];
                const uint32_t bytes = (uint32_t)(soff[kb * KC + KC] - o0);
                if (!PRE && i == 0) {  // issued at entry: its sizes are written, now the arrive
                    mbar_arrive(cfull);
                    continue;
                }
                mbar_expect_tx(cfull + s, bytes + G::XB);
                bk_bulk_g2s(cst, wz + o0, bytes, cfull + s);
#pragma unroll
                for (int j = 0; j < KC; j++) tma_2d(xring + xs * G::XB + j * BN * 128, &tx, ((st0 + i) * KC + j) * 64, 0, cfull + s);
            }
        }
        return;
    }
    const int g = threadIdx.x / 128, t = threadIdx.x % 128;
    float accs[NACC][BN / 2];
#pragma unroll
    for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < BN / 2; i++) accs[a][i] = 0.f;
    uint32_t frag[2][KC * 16];  // double-buffered A fragments: stage i decodes into frag[i % 2]
    {
        // lean stage loop (LEAN 1: per-warpgroup instances, LEAN 2: one copy): uniform slot / phase / x-slot counters
        // stepped by CWG (CS % CWG == 0), 32-bit shared addresses, pinned per-thread box offsets.
        const uint32_t a_ring = smem_u32(smem), a_cfull = smem_u32(cfull), a_cempty = smem_u32(cempty);
        const uint32_t a_xempty = smem_u32(xempty), a_sizes = smem_u32(sizes);
        const uint32_t dlo0 = (uint32_t)gmma_desc(xring);  // descriptor low word of x slot 0 (high word 0x40000040)
        const uint32_t o_hdr = bkl_pin((uint32_t)((t / 32) * 16 + (t % 32) / 4)), o_s = bkl_pin(64u + 32u * (uint32_t)t);
        const uint32_t o_n = bkl_pin(64u + 4096u + 16u * (uint32_t)t), o_raw = bkl_pin(6208u + 4u * (uint32_t)(t % 4));
        const uint32_t o_rawbox = bkl_pin(64u * (uint32_t)t);
        auto run = [&](const int GG) {
            int cs = GG, cph = 0, xsl = GG, xprev = 0;
            auto stage = [&](int i, uint32_t* f) {
                bkl_wait(a_cfull + 8u * (uint32_t)cs, (uint32_t)cph);
                const uint32_t cst = a_ring + (uint32_t)cs * (uint32_t)G::CSLOT;
                int sz[KC];
                {
                    const uint2 v = bkl_v2(a_sizes + 8u * (uint32_t)cs);
                    sz[0] = (int)v.x;
                    sz[1] = (int)v.y;
                }
                {  // both boxes' loads first (dev/patch_bkz_fuse2.py)
                    bkz_decode2_a(cst, sz[0], sz[1], f, o_hdr, o_s, o_n, o_raw, o_rawbox);
                }
                fence_frag<KC * 16>(f);
                // the weight slot is decoded into registers: free it now (one arrive per warp)
                __syncwarp();
                if (t % 32 == 0 && i + CS < NS) bkl_arrive(a_cempty + 8u * (uint32_t)cs);
                // The previous stage's WGMMAs (issued before this decode, far shorter than it) are done: free its x slot.
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                if (i >= CWG && t == 0 && i - CWG + G::XS < NS) bkl_arrive(a_xempty + 8u * (uint32_t)xprev);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                const uint32_t dlo = dlo0 + (((uint32_t)xsl * (uint32_t)G::XB) >> 4);
    #pragma unroll
                for (int j = 0; j < KC; j++) {
    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const uint64_t db = ((uint64_t)0x40000040u << 32) | (uint64_t)(dlo + (uint32_t)((j * BN * 128) >> 4) + 2u * k);
                        wgmma_rs(accs[(j * 4 + k) % NACC], f + 16 * j + 4 * k, db, 1);
                    }
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                xprev = xsl;
                cs += CWG;
                if (cs >= CS) { cs -= CS; cph ^= 1; }
                xsl += CWG;
                if (xsl >= G::XS) xsl -= G::XS;
            };
            int i = GG;
            for (; i + CWG < NS; i += 2 * CWG) {
                stage(i, frag[0]);
                fence_frag<KC * 16>(frag[1]);
                stage(i + CWG, frag[1]);
                fence_frag<KC * 16>(frag[0]);
            }
            if (i < NS) stage(i, frag[0]);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        };
        {  // warp-uniform by broadcast (CUTLASS's canonical_warp_group_idx idiom)
            run(__shfl_sync(0xFFFFFFFFu, g, 0));
        }
    }
    fence_frag<KC * 16>(frag[0]);
    fence_frag<KC * 16>(frag[1]);
#pragma unroll
    for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
    float* acc = accs[0];
#pragma unroll
    for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int q = 0; q < BN / 2; q++) acc[q] += accs[a][q];
    if (CWG > 1) {  // the other warpgroups' partials into warpgroup 0 ([warpgroup - 1][q][thread]: conflict-free)
        if (g > 0) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) red[((g - 1) * (BN / 2) + q) * 128 + t] = acc[q];
        }
        asm volatile("bar.sync 2, %0;" :: "r"(128 * CWG) : "memory");
        if (g > 0) return;
        for (int p = 0; p < CWG - 1; p++) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) acc[q] += red[(p * (BN / 2) + q) * 128 + t];
        }
    }
    const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
    const int unit = w;
    if (SP > 1) {
        // Split-K through DSMEM: every rank but the last pushes its FP32 accumulators into the last rank's receive
        // buffer (st.async, completing on its rbar by byte count) and is done; the last rank (the most stages when
        // the split is uneven) adds them and stores every column, so no exchange follows its own loop.
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        constexpr int q = SP - 1;
        if (ks != q) {
            const int slot = ks * G::UNITS + unit;
            const uint32_t rdst = bg_mapa(recv + slot * G::UNIT_FLOATS + l * 4, q), rb = bg_mapa(rbar, q);
#pragma unroll
            for (int j4 = 0; j4 < BN / 8; j4++)
                bg_st_async4(rdst + j4 * 512, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            return;
        }
        bg_wait_cluster(rbar, 0);
        {
            for (int p = 0; p < SP - 1; p++) {
                const float* src = recv + (p * G::UNITS + unit) * G::UNIT_FLOATS + l * 4;
#pragma unroll
                for (int j4 = 0; j4 < BN / 8; j4++) {
                    const float4 v = *(const float4*)(src + j4 * 128);
                    acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
                }
            }
        }
    }
    // acc[4j + q] (warp w, lane l): W row 16 w + l / 4 (+8 for q >= 2) = output column, token 8 j + 2 (l % 4) + (q & 1).
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            *(__nv_bfloat16*)(ostage + (8 * j + 2 * (l % 4) + (q & 1)) * G::OP + (16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                __float2bfloat16(acc[4 * j + q]);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int col0 = rt * 64;
#pragma unroll 4
    for (int e = threadIdx.x; e < BN * 8; e += 128) {
        const int tok = e / 8, ch = e % 8;
        if (tok < M)
            *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(ostage + tok * G::OP + ch * 16);
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}

// host launcher (from BKZ_LAUNCHF: grid (N / 64, 1, SP), cluster (1, 1, SP), the CTAs' first-box offsets as a
// kernel parameter)
void run(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 2304, K = 8192;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 16 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                off.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == Nout, "qkv_gate_m16: operands");
    TORCH_CHECK(first.numel() == (Nout / 64) * SP && first.device().is_cpu() && first.scalar_type() == at::kInt,
                "qkv_gate_m16: first offsets");
    const int smem = BkzShape::smem_bytes(K);
    static bool attr_ = false;
    if (!attr_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    BkzFirst p = {};
    for (int i = 0; i < (Nout / 64) * SP; i++) p.o0[i] = first.data_ptr<int32_t>()[i];
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, BN);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Nout / 64, 1, SP);
    cfg.blockDim = dim3(BkzShape::THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = SP;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (const int32_t*)off.data_ptr(), p, tx,
                                      (__nv_bfloat16*)out.data_ptr(), M, Nout, K));
}

}  // namespace c_qkv_gate_m16

// ===== case qkv_gate_m32: proj_bkz<32, 8, 2, 2, 3, 2, 3, 0, 1> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_qkv_gate_m32 {
constexpr int BN = 32;
constexpr int CS = 8;
constexpr int KC = 2;
constexpr int CWG = 2;
constexpr int SP = 3;
constexpr int NACC = 2;
constexpr int LEAN = 3;
constexpr int PRE = 0;
constexpr int FMT = 1;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t bg_mapa(const void* local, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}
// 16 bytes into another CTA's shared memory, completing on that CTA's mbarrier by byte count (no fence needed).
__device__ __forceinline__ void bg_st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bg_wait_cluster(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
// ---- bulk-fed swapped WGMMA engine ("bk"): see tools/make_bk_variant.py.
__device__ __forceinline__ void bk_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// ---- compressed bulk-fed swapped WGMMA engine ("bkz"), register-A form: see tools/make_bkz_variant.py, tools/bkz.py.
__device__ __forceinline__ uint32_t bkz_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Four BF16 words from four sign/mantissa bytes s and four exponent bytes e: w = sign << 15 | e << 7 | mantissa.
__device__ __forceinline__ void bkz_words(uint32_t s, uint32_t e, uint32_t& w01, uint32_t& w23) {
    const uint32_t lo = bkz_bitsel(e << 7, s, 0x80808080u);  // low bytes: e & 1, mantissa
    const uint32_t hi = bkz_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, e >> 1
    w01 = __byte_perm(lo, hi, 0x5140);
    w23 = __byte_perm(lo, hi, 0x7362);
}
// BKZ2b (dev/patch_bkz2b.py): eight elements' A-fragment words from their low bytes (loA: elements 0-3, loB: 4-7),
// their nibble word nw (bits 0-2 gA, 3 sB, 4-6 gB, 7 sA per byte) and the rows' high-byte bases c4 (bytes C', C', C'', C'').
__device__ __forceinline__ void bkz2b_words(uint32_t loA, uint32_t loB, uint32_t nw, uint32_t c4, uint32_t* f) {
    const uint32_t hiA = c4 + (nw & 0x87878787u);
    const uint32_t hiB = c4 + ((nw >> 4) & 0x07070707u) + ((nw << 4) & 0x80808080u);
    f[0] = __byte_perm(loA, hiA, 0x5140);
    f[1] = __byte_perm(loA, hiA, 0x7362);
    f[2] = __byte_perm(loB, hiB, 0x5140);
    f[3] = __byte_perm(loB, hiB, 0x7362);
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
template <int R> __device__ __forceinline__ void fence_frag(uint32_t* a) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
// ---- lean bkz consumer helpers (dev/patch_bkz_percase.py): 32-bit shared addresses, pinned thread constants
__device__ __forceinline__ uint32_t bkl_pin(uint32_t v) {  // an opaque copy: ptxas keeps it, cannot recompute it
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u8(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint2 bkl_v2(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint4 bkl_v4(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void bkl_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bkl_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// ---- fused two-box decode (dev/patch_bkz_fuse2.py): both boxes' shared loads first, straight-line decode, then the
// rare raw-box / raw-row patches; same output as bkz_decode_frag_a on each box
__device__ __forceinline__ void bkz_words_box_a(uint32_t h0, uint32_t h1, uint4 s0, uint4 s1, uint4 n, uint32_t* f) {
    const uint32_t b4 = __byte_perm(h0, h1, 0x4400);
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const uint32_t nw[4] = {n.x, n.y, n.z, n.w};
    {
#pragma unroll
        for (int q = 0; q < 4; q++) bkz2b_words(sw[2 * q], sw[2 * q + 1], nw[q], b4, f + 4 * q);
    }
}
__device__ __forceinline__ void bkz_patch_a(uint32_t cbox, int size, uint32_t h0, uint32_t h1, uint32_t* f,
                                            uint32_t o_raw, uint32_t o_rawbox) {
    if (size == 8192) {  // raw box: the fragments verbatim
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 v = bkl_v4(cbox + o_rawbox + 16 * j);
            f[4 * j] = v.x; f[4 * j + 1] = v.y; f[4 * j + 2] = v.z; f[4 * j + 3] = v.w;
        }
        return;
    }
    if (h0 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h0 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q] = bkl_u32(rr + 32 * q); f[4 * q + 2] = bkl_u32(rr + 32 * q + 16); }
    }
    if (h1 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h1 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q + 1] = bkl_u32(rr + 32 * q); f[4 * q + 3] = bkl_u32(rr + 32 * q + 16); }
    }
}
__device__ __forceinline__ void bkz_decode2_a(uint32_t c0, int sz0, int sz1, uint32_t* f, uint32_t o_hdr, uint32_t o_s,
                                              uint32_t o_n, uint32_t o_raw, uint32_t o_rawbox) {
    const uint32_t c1 = c0 + (uint32_t)sz0;
    const uint32_t h00 = bkl_u8(c0 + o_hdr), h01 = bkl_u8(c0 + o_hdr + 8);
    const uint32_t h10 = bkl_u8(c1 + o_hdr), h11 = bkl_u8(c1 + o_hdr + 8);
    const uint4 s00 = bkl_v4(c0 + o_s), s01 = bkl_v4(c0 + o_s + 16), n0 = bkl_v4(c0 + o_n);
    const uint4 s10 = bkl_v4(c1 + o_s), s11 = bkl_v4(c1 + o_s + 16), n1 = bkl_v4(c1 + o_n);
    bkz_words_box_a(h00, h01, s00, s01, n0, f);
    bkz_words_box_a(h10, h11, s10, s11, n1, f + 16);
    if (sz0 != 6208) bkz_patch_a(c0, sz0, h00, h01, f, o_raw, o_rawbox);  // warpgroup-uniform branch (box sizes)
    if (sz1 != 6208) bkz_patch_a(c1, sz1, h10, h11, f + 16, o_raw, o_rawbox);
}
// the largest x ring (cs .. xs slots) that fits beside the weight ring and the rest of shared memory
__host__ __device__ constexpr int bkz_xs_fit(int cs, int fixed, int xb, int xs) {
    return fixed + xs * (xb + 8) <= 227 * 1024 || xs <= cs ? xs : bkz_xs_fit(cs, fixed, xb, xs - 1);
}
struct BkzShape {
    static constexpr int UNITS = 4;                           // 16-row x BN units (one per consumer warp), all owned by rank SP - 1
    static constexpr int UNIT_FLOATS = 16 * BN;
    static constexpr int RECV = SP > 1 ? (SP - 1) * UNITS * UNIT_FLOATS * 4 : 0;
    static constexpr int CB = KC * 8192;                      // compressed capacity per stage (a raw box is 8 KB)
    static constexpr int XB = KC * BN * 128;                  // x per stage
    static constexpr int CSLOT = CB;                          // weight slot: freed once decoded
    static constexpr int OP_ = 128 + 16;
    static constexpr int REST = ((BN * OP_ + 1023) / 1024) * 1024 + (CWG - 1) * 128 * (BN / 2) * 4 +
                                (SP > 1 ? (SP - 1) * 4 * 16 * BN * 4 : 0) + (2 * CS + 1) * 8 +
                                ((CS * KC * 4 + 7) / 8) * 8 + 520;  // the rest of smem_bytes at K = 8192
    static constexpr int XS = bkz_xs_fit(CS, CS * CB + REST, XB, CS + CWG);  // x slots: held until their WGMMAs retire
    static constexpr int CRING = CS * CSLOT + XS * XB;
    static constexpr int OP = 128 + 16;                       // staged BF16 token row pitch (64 columns + 16 bytes)
    static constexpr int OUT_STAGE = ((BN * OP + 1023) / 1024) * 1024;
    static constexpr int THREADS = 128 * CWG + 32;
    static constexpr int RED = (CWG - 1) * 128 * (BN / 2) * 4;  // the other warpgroups' FP32 partials
    static constexpr int SIZES = ((CS * KC * 4 + 7) / 8) * 8;  // int32 box sizes per slot (producer-written)
    static __host__ __device__ constexpr int smem_bytes(int K) {
        return CRING + OUT_STAGE + RED + RECV + (2 * CS + 1 + XS) * 8 + SIZES + ((K / 64 + 1) * 4 + 7) / 8 * 8;
    }
};
// Threads 0..128 CWG - 1: the consumer warpgroups (W rows 64 rt.., BN tokens; warpgroup g runs stages g, g + CWG, ...);
// the last warp: the producer (one thread issues).
struct BkzFirst { int32_t o0[160]; };
// per CTA (rt SP + ks): byte offset of its first box (prepare)
struct BkzPre { int32_t o[160 * 37]; };
__device__ __forceinline__ void bkz_expect_tx(uint64_t* bar, uint32_t bytes) {  // expect bytes, no arrive
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

__global__ void __launch_bounds__(128 * CWG + 32, 1) kern(const uint8_t* __restrict__ wz, const int32_t* __restrict__ off,
                                                              const __grid_constant__ BkzFirst first,
                                                              const __grid_constant__ CUtensorMap tx,
                                                              __nv_bfloat16* __restrict__ out, int M, int Nout, int K) {
    using G = BkzShape;
    static_assert(CS % CWG == 0 && CS >= 2 * CWG, "a ring slot must always belong to one consumer warpgroup (phase order)");
    static_assert(CWG >= 1 && CWG <= 4 && (KC == 1 || KC == 2) && 4 * KC % NACC == 0, "bkz instance");
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* ostage = smem + G::CRING;
    float* red = (float*)(ostage + G::OUT_STAGE);
    float* recv = (float*)((uint8_t*)red + G::RED);
    uint64_t* cfull = (uint64_t*)((uint8_t*)recv + G::RECV);
    uint64_t* cempty = cfull + CS;
    uint64_t* rbar = cempty + CS;
    uint64_t* xempty = rbar + 1;                                // x slots: free once their WGMMAs retired
    int32_t* sizes = (int32_t*)(xempty + G::XS);
    int32_t* soff = (int32_t*)((uint8_t*)sizes + G::SIZES);  // this CTA's box offsets (NS KC + 1 entries)
    uint8_t* xring = smem + CS * G::CSLOT;                      // x tile of stage i: slot i % XS

    const int rt = blockIdx.x, ks = SP > 1 ? blockIdx.z : 0;  // ks == %cluster_ctarank: the cluster is (1, 1, SP)
    const int KT = K / 64, NSA = KT / KC;                       // stages over all of K
    const int st0 = SP > 1 ? ks * NSA / SP : 0;                 // this rank's first stage
    const int NS = SP > 1 ? (ks + 1) * NSA / SP - st0 : NSA;    // stages this CTA runs
    if (threadIdx.x == 128 * CWG) {  // the producer: barriers, then stage 0 before any dependent load
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < CS; s++) { mbar_init(cfull + s, 1); mbar_init(cempty + s, 4); }  // one arrive per warp
        for (int s = 0; s < G::XS; s++) mbar_init(xempty + s, 1);
        if (SP > 1) {  // the last rank's: completes once every byte the other ranks push into it has landed
            mbar_init(rbar, 1);
            mbar_expect_tx(rbar, (uint32_t)(ks == SP - 1 ? (SP - 1) * G::UNITS * G::UNIT_FLOATS * 4 : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // stage 0: KC raw-box sizes from the first box (an upper bound on its packed boxes; the buffer is padded);
        // its box sizes and the arrive follow once the offsets are in shared memory
        {
        bkz_expect_tx(cfull, KC * 8192 + G::XB);
        bk_bulk_g2s(smem, wz + first.o0[rt * SP + ks], KC * 8192, cfull);
#pragma unroll
        for (int j = 0; j < KC; j++) tma_2d(xring + j * BN * 128, &tx, (st0 * KC + j) * 64, 0, cfull);
        }
    }
    {   // the CTA's box offsets, once, into shared memory
        const int32_t* boff = off + ((size_t)rt * KT + (size_t)st0 * KC);
        for (int e = threadIdx.x; e <= NS * KC; e += blockDim.x) soff[e] = boff[e];
    }
    __syncthreads();
    
    if (SP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if (threadIdx.x >= 128 * CWG) {
        if (threadIdx.x == 128 * CWG) {
            for (int i = PRE ? (NS < (CS < PRE ? CS : PRE) ? NS : (CS < PRE ? CS : PRE)) : 0; i < NS; i++) {
                const int s = i % CS;
                if (i >= CS) mbar_wait(cempty + s, ((i / CS) - 1) & 1);
                const int xs = i % G::XS;
                if (i >= G::XS) mbar_wait(xempty + xs, ((i / G::XS) - 1) & 1);
                uint8_t* cst = smem + s * G::CSLOT;
                const int kb = i;
                const int32_t o0 = soff[kb * KC];
#pragma unroll
                for (int j = 0; j < KC; j++) sizes[s * KC + j] = soff[kb * KC + j + 1] - soff[kb * KC + j];
                const uint32_t bytes = (uint32_t)(soff[kb * KC + KC] - o0);
                if (!PRE && i == 0) {  // issued at entry: its sizes are written, now the arrive
                    mbar_arrive(cfull);
                    continue;
                }
                mbar_expect_tx(cfull + s, bytes + G::XB);
                bk_bulk_g2s(cst, wz + o0, bytes, cfull + s);
#pragma unroll
                for (int j = 0; j < KC; j++) tma_2d(xring + xs * G::XB + j * BN * 128, &tx, ((st0 + i) * KC + j) * 64, 0, cfull + s);
            }
        }
        return;
    }
    const int g = threadIdx.x / 128, t = threadIdx.x % 128;
    float accs[NACC][BN / 2];
#pragma unroll
    for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < BN / 2; i++) accs[a][i] = 0.f;
    uint32_t frag[2][KC * 16];  // double-buffered A fragments: stage i decodes into frag[i % 2]
    {
        // lean stage loop (LEAN 1: per-warpgroup instances, LEAN 2: one copy): uniform slot / phase / x-slot counters
        // stepped by CWG (CS % CWG == 0), 32-bit shared addresses, pinned per-thread box offsets.
        const uint32_t a_ring = smem_u32(smem), a_cfull = smem_u32(cfull), a_cempty = smem_u32(cempty);
        const uint32_t a_xempty = smem_u32(xempty), a_sizes = smem_u32(sizes);
        const uint32_t dlo0 = (uint32_t)gmma_desc(xring);  // descriptor low word of x slot 0 (high word 0x40000040)
        const uint32_t o_hdr = bkl_pin((uint32_t)((t / 32) * 16 + (t % 32) / 4)), o_s = bkl_pin(64u + 32u * (uint32_t)t);
        const uint32_t o_n = bkl_pin(64u + 4096u + 16u * (uint32_t)t), o_raw = bkl_pin(6208u + 4u * (uint32_t)(t % 4));
        const uint32_t o_rawbox = bkl_pin(64u * (uint32_t)t);
        auto run = [&](const int GG) {
            int cs = GG, cph = 0, xsl = GG, xprev = 0;
            auto stage = [&](int i, uint32_t* f) {
                bkl_wait(a_cfull + 8u * (uint32_t)cs, (uint32_t)cph);
                const uint32_t cst = a_ring + (uint32_t)cs * (uint32_t)G::CSLOT;
                int sz[KC];
                {
                    const uint2 v = bkl_v2(a_sizes + 8u * (uint32_t)cs);
                    sz[0] = (int)v.x;
                    sz[1] = (int)v.y;
                }
                {  // both boxes' loads first (dev/patch_bkz_fuse2.py)
                    bkz_decode2_a(cst, sz[0], sz[1], f, o_hdr, o_s, o_n, o_raw, o_rawbox);
                }
                fence_frag<KC * 16>(f);
                // the weight slot is decoded into registers: free it now (one arrive per warp)
                __syncwarp();
                if (t % 32 == 0 && i + CS < NS) bkl_arrive(a_cempty + 8u * (uint32_t)cs);
                // The previous stage's WGMMAs (issued before this decode, far shorter than it) are done: free its x slot.
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                if (i >= CWG && t == 0 && i - CWG + G::XS < NS) bkl_arrive(a_xempty + 8u * (uint32_t)xprev);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                const uint32_t dlo = dlo0 + (((uint32_t)xsl * (uint32_t)G::XB) >> 4);
    #pragma unroll
                for (int j = 0; j < KC; j++) {
    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const uint64_t db = ((uint64_t)0x40000040u << 32) | (uint64_t)(dlo + (uint32_t)((j * BN * 128) >> 4) + 2u * k);
                        wgmma_rs(accs[(j * 4 + k) % NACC], f + 16 * j + 4 * k, db, 1);
                    }
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                xprev = xsl;
                cs += CWG;
                if (cs >= CS) { cs -= CS; cph ^= 1; }
                xsl += CWG;
                if (xsl >= G::XS) xsl -= G::XS;
            };
            int i = GG;
            for (; i + CWG < NS; i += 2 * CWG) {
                stage(i, frag[0]);
                fence_frag<KC * 16>(frag[1]);
                stage(i + CWG, frag[1]);
                fence_frag<KC * 16>(frag[0]);
            }
            if (i < NS) stage(i, frag[0]);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        };
        {  // warp-uniform by broadcast (CUTLASS's canonical_warp_group_idx idiom)
            run(__shfl_sync(0xFFFFFFFFu, g, 0));
        }
    }
    fence_frag<KC * 16>(frag[0]);
    fence_frag<KC * 16>(frag[1]);
#pragma unroll
    for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
    float* acc = accs[0];
#pragma unroll
    for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int q = 0; q < BN / 2; q++) acc[q] += accs[a][q];
    if (CWG > 1) {  // the other warpgroups' partials into warpgroup 0 ([warpgroup - 1][q][thread]: conflict-free)
        if (g > 0) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) red[((g - 1) * (BN / 2) + q) * 128 + t] = acc[q];
        }
        asm volatile("bar.sync 2, %0;" :: "r"(128 * CWG) : "memory");
        if (g > 0) return;
        for (int p = 0; p < CWG - 1; p++) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) acc[q] += red[(p * (BN / 2) + q) * 128 + t];
        }
    }
    const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
    const int unit = w;
    if (SP > 1) {
        // Split-K through DSMEM: every rank but the last pushes its FP32 accumulators into the last rank's receive
        // buffer (st.async, completing on its rbar by byte count) and is done; the last rank (the most stages when
        // the split is uneven) adds them and stores every column, so no exchange follows its own loop.
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        constexpr int q = SP - 1;
        if (ks != q) {
            const int slot = ks * G::UNITS + unit;
            const uint32_t rdst = bg_mapa(recv + slot * G::UNIT_FLOATS + l * 4, q), rb = bg_mapa(rbar, q);
#pragma unroll
            for (int j4 = 0; j4 < BN / 8; j4++)
                bg_st_async4(rdst + j4 * 512, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            return;
        }
        bg_wait_cluster(rbar, 0);
        {
            for (int p = 0; p < SP - 1; p++) {
                const float* src = recv + (p * G::UNITS + unit) * G::UNIT_FLOATS + l * 4;
#pragma unroll
                for (int j4 = 0; j4 < BN / 8; j4++) {
                    const float4 v = *(const float4*)(src + j4 * 128);
                    acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
                }
            }
        }
    }
    // acc[4j + q] (warp w, lane l): W row 16 w + l / 4 (+8 for q >= 2) = output column, token 8 j + 2 (l % 4) + (q & 1).
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            *(__nv_bfloat16*)(ostage + (8 * j + 2 * (l % 4) + (q & 1)) * G::OP + (16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                __float2bfloat16(acc[4 * j + q]);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int col0 = rt * 64;
#pragma unroll 4
    for (int e = threadIdx.x; e < BN * 8; e += 128) {
        const int tok = e / 8, ch = e % 8;
        if (tok < M)
            *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(ostage + tok * G::OP + ch * 16);
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}

// host launcher (from BKZ_LAUNCHF: grid (N / 64, 1, SP), cluster (1, 1, SP), the CTAs' first-box offsets as a
// kernel parameter)
void run(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 2304, K = 8192;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 32 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                off.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == Nout, "qkv_gate_m32: operands");
    TORCH_CHECK(first.numel() == (Nout / 64) * SP && first.device().is_cpu() && first.scalar_type() == at::kInt,
                "qkv_gate_m32: first offsets");
    const int smem = BkzShape::smem_bytes(K);
    static bool attr_ = false;
    if (!attr_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    BkzFirst p = {};
    for (int i = 0; i < (Nout / 64) * SP; i++) p.o0[i] = first.data_ptr<int32_t>()[i];
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, BN);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Nout / 64, 1, SP);
    cfg.blockDim = dim3(BkzShape::THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = SP;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (const int32_t*)off.data_ptr(), p, tx,
                                      (__nv_bfloat16*)out.data_ptr(), M, Nout, K));
}

}  // namespace c_qkv_gate_m32

// ===== case qkv_gate_m256: from _QSK_SRC (own source; hard-coded below by hand)
// needs #include <torch/extension.h>
// needs #include <ATen/cuda/CUDAContext.h>
// needs #include <c10/cuda/CUDAException.h>
// needs #include <cuda_bf16.h>
// needs #include <cudaTypedefs.h>
// needs #include <cuda.h>
// needs #include <cstdint>
namespace c_qkv_gate_m256 {

namespace {
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t gdesc(const void* p) {  // K-major, 128B swizzle, 8-row groups 1024 B apart
  const uint32_t a = sa(p);
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
               :: "r"(sa(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(sa(dst)), "l"(map), "r"(c0), "r"(c1), "r"(sa(bar)) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(sa(dst)), "l"(src), "r"(bytes), "r"(sa(bar)) : "memory");
}
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int N> __device__ __forceinline__ void qsk_mma(float* d, uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void qsk_mma<144>(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
               " wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]) : "l"(da), "l"(db));
}


// grid: blockIdx.x = (nt * MT + mt) * SPLIT + r; TM 1: %globaltimer stamps tst[blockIdx][4] = entry, first stage
// (WG 0), WG 0 loop end, last owner store end. D > 0 (SPLIT 2): asymmetric split-K, rank 0 takes k stages [NS - D, 2 NS)
// and owns the whole tile, rank 1 takes [0, NS - D) and sends its whole partial (the owner waits on its arrivals).
// X 1 (MW 1, CW 2, SPLIT 2): the two k ranks of a tile form a cluster; WG 0 assembles the rows this CTA keeps, WG 1 the
// rows it hands over (one DSMEM bulk copy into the partner's receive buffer, completing a local mbarrier there).
constexpr int M = 256, BN = 144, MW = 1, CW = 2, SPLIT = 2, S = 8, RL = 0, TM = 0, D = 0, X = 3;  // _QSK_CFG[256]
__global__ void __launch_bounds__(128 * MW * CW + 32, 1) kern(const __grid_constant__ CUtensorMap tx,
    const uint8_t* __restrict__ wp, __nv_bfloat16* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt,
    unsigned long long* __restrict__ tst, int perm) {
  constexpr int K = 8192, N = 2304, BK = 64, KR = K / SPLIT, NS = KR / BK, MT = M / (64 * MW), NWG = MW * CW;
  constexpr int SX = 64 * MW * BK * 2, SW = BN * BK * 2, ST = SX + SW;
  constexpr int ND = BN / 2, Q = ND / 4;  // accumulator floats / float4 per thread
  constexpr int WPR = 4 * MW / SPLIT;     // 16-row warps owned per rank
  static_assert(4 * MW % SPLIT == 0 && ST % 1024 == 0 && NS % CW == 0 && D % CW == 0 && (D == 0 || SPLIT == 2), "config");
  constexpr int RB = BN * 128;  // half-tile partial: 32 rows x BN FP32
  extern __shared__ __align__(1024) uint8_t smraw[];
  uint8_t* sm = X == 1 ? smraw : (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  if constexpr (X == 1) { if (sa(smraw) & 1023) __trap(); }  // no alignment pad left in the 227 KB
  uint8_t* recv = sm + S * ST;
  uint64_t* full = (uint64_t*)(sm + S * ST + (X == 1 ? RB : 0));
  uint64_t* empty = full + S;
  uint64_t* rbar = empty + S;
  // block order (a plain launch fills each GPC with consecutive blocks, and SMs of one GPC reading the same lines at
  // once share the L2 reads): perm 0: b = (nt MT + mt) SPLIT + r; 1: b = (mt NT + nt) SPLIT + r; 2: b = r NT MT + nt MT
  // + mt (rank-major: a GPC's 16 CTAs = 4 W tiles x 4 token tiles of one k range); 3: b = r NT MT + mt NT + nt
  constexpr int NT = N / BN;
  const int b = blockIdx.x;
  const int r = perm >= 2 ? b / (NT * MT) : b % SPLIT;
  const int c = perm >= 2 ? b % (NT * MT) : b / SPLIT;
  const int nt = (perm & 1) ? c % NT : c / MT, mt = (perm & 1) ? c / NT : c % MT, tile = nt * MT + mt;
  const int gs0 = D == 0 ? r * NS : (r == 0 ? NS - D : 0);  // first global 64-k stage of this rank
  const int ns = D == 0 ? NS : (r == 0 ? NS + D : NS - D);   // stages of this rank
  const int g = threadIdx.x / 128, tid = threadIdx.x % 128;
  if constexpr (TM) { if (threadIdx.x == 0) tst[blockIdx.x * 8] = gtime(); }
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; s++) { mbar_init(full + s, 1); mbar_init(empty + s, MW); }
    if constexpr (X == 1) { mbar_init(rbar, 1); mbar_expect_tx(rbar, RB); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (X == 1) asm volatile("barrier.cluster.arrive.release;" ::: "memory");  // waited for by the sender only
  if (g == NWG) {  // producer warp
    if (tid == 0) {
      const uint8_t* wbase = wp + ((size_t)nt * (K / BK) + gs0) * SW;  // packed [nt][global stage][BN][64]
      for (int s = 0; s < ns; s++) {
        const int slot = s % S;
        if (s >= S) mbar_wait(empty + slot, ((s / S) - 1) & 1);
        uint8_t* dst = sm + slot * ST;
        mbar_expect_tx(full + slot, ST);
        tma_2d(dst, &tx, (gs0 + s) * BK, mt * 64 * MW, full + slot);
        bulk_g2s(dst + SX, wbase + (size_t)s * SW, SW, full + slot);
      }
    }
    return;
  }
  const int mw = g % MW, cw = g / MW;
  float d[ND];
#pragma unroll
  for (int i = 0; i < ND; i++) d[i] = 0.f;
  int prev = -1;
  if constexpr (TM) { if (g == 0) { mbar_wait(full, 0); if (tid == 0) tst[blockIdx.x * 8 + 1] = gtime(); } }
  for (int s = cw; s < ns; s += CW) {
    const int slot = s % S;
    mbar_wait(full + slot, (s / S) & 1);
    const uint64_t da = gdesc(sm + slot * ST + mw * 8192), db = gdesc(sm + slot * ST + SX);
    fence_acc<ND>(d);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; k++) qsk_mma<BN>(d, da + 2 * k, db + 2 * k);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    fence_acc<ND>(d);
    if constexpr (RL == 0) {
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      fence_acc<ND>(d);
      if (tid == 0) mbar_arrive(empty + slot);
    } else {
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      fence_acc<ND>(d);
      if (prev >= 0 && tid == 0) mbar_arrive(empty + prev % S);
      prev = s;
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  fence_acc<ND>(d);
  if constexpr (TM) { if (threadIdx.x == 0) tst[blockIdx.x * 8 + 2] = gtime(); }
  if constexpr (X == 1 || X == 3) {
    static_assert(MW == 1 && CW == 2 && SPLIT == 2 && D == 0, "X 1 / 3 config");
    const int warp = tid / 32, lane = tid % 32, t64 = tid % 64;
    const bool stay = warp / 2 == r;  // rows 32 r .. 32 r + 31 stay here
    float4* L = (float4*)sm;          // WG 0's hand-over rows, then the CTA's sum of them (sent)
    float4* T = (float4*)(sm + RB);   // WG 1's kept rows
    if (cw == 0 && !stay) {
#pragma unroll
      for (int q = 0; q < Q; q++) L[q * 64 + t64] = make_float4(d[4 * q], d[4 * q + 1], d[4 * q + 2], d[4 * q + 3]);
    }
    if (cw == 1 && stay) {
#pragma unroll
      for (int q = 0; q < Q; q++) T[q * 64 + t64] = make_float4(d[4 * q], d[4 * q + 1], d[4 * q + 2], d[4 * q + 3]);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if ((cw == 0) != stay) return;
    if (cw == 1 && X == 3) {  // hand-over rows: add WG 0's, write the sum to the L2 workspace, one release-add
      float4* wsv = (float4*)ws + (size_t)(tile * 2 + (1 - r)) * Q * 64;
#pragma unroll
      for (int q = 0; q < Q; q++) {
        const float4 v = L[q * 64 + t64];
        __stcg(wsv + q * 64 + t64, make_float4(d[4 * q] + v.x, d[4 * q + 1] + v.y, d[4 * q + 2] + v.z, d[4 * q + 3] + v.w));
      }
      asm volatile("bar.sync 2, 64;" ::: "memory");
      if (t64 == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(cnt + tile) : "memory");
        if constexpr (TM) atomicMax(tst + blockIdx.x * 8 + 5, (unsigned long long)gtime());
      }
      return;
    }
    if (cw == 1) {  // hand-over rows: add WG 0's, send the sum to the partner (its kept rows)
#pragma unroll
      for (int q = 0; q < Q; q++) {
        const float4 v = L[q * 64 + t64];
        L[q * 64 + t64] = make_float4(d[4 * q] + v.x, d[4 * q + 1] + v.y, d[4 * q + 2] + v.z, d[4 * q + 3] + v.w);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync 2, 64;" ::: "memory");
      if (t64 == 0) {
        uint32_t rdst, rb;
        asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(sa(recv)), "r"(r ^ 1));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(sa(rbar)), "r"(r ^ 1));
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(rdst), "r"(sa(L)), "r"(RB), "r"(rb) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        if constexpr (TM) atomicMax(tst + blockIdx.x * 8 + 5, (unsigned long long)gtime());
      }
      return;
    }
    // kept rows (WG 0): + WG 1's + the partner's hand-over
#pragma unroll
    for (int q = 0; q < Q; q++) {
      const float4 v = T[q * 64 + t64];
      d[4 * q] += v.x; d[4 * q + 1] += v.y; d[4 * q + 2] += v.z; d[4 * q + 3] += v.w;
    }
    if constexpr (TM) { if (lane == 0) atomicMax(tst + blockIdx.x * 8 + 4, (unsigned long long)gtime()); }
    const float4* R;
    if constexpr (X == 1) {
      mbar_wait(rbar, 0);
      R = (const float4*)recv;
    } else {  // owner calls counted on cnt[512 + tile] (2 per call): generation g waits for 2 (g + 1) sender arrivals
      if (t64 == 0) {
        const int target = (atomicAdd(cnt + 512 + tile, 1) / 2 + 1) * 2;
        while (ld_acquire(cnt + tile) < target) { }
      }
      asm volatile("bar.sync 3, 64;" ::: "memory");
      R = (const float4*)ws + (size_t)(tile * 2 + r) * Q * 64;
    }
    if constexpr (TM) { if (lane == 0) atomicMax(tst + blockIdx.x * 8 + 6, (unsigned long long)gtime()); }
#pragma unroll
    for (int q = 0; q < Q; q++) {
      const float4 v = X == 1 ? R[q * 64 + t64] : __ldcg(R + q * 64 + t64);
      d[4 * q] += v.x; d[4 * q + 1] += v.y; d[4 * q + 2] += v.z; d[4 * q + 3] += v.w;
    }
    if constexpr (TM) { if (lane == 0) atomicMax(tst + blockIdx.x * 8 + 7, (unsigned long long)gtime()); }
    // BF16 rows [32][BN] staged with a padded stride (bank spread), then 16-byte coalesced stores
    constexpr int RS = BN * 2 + 16;
    uint8_t* stg = sm + 2 * RB;
    const int lr = (warp % 2) * 16 + lane / 4;
#pragma unroll
    for (int j = 0; j < BN / 8; j++) {
      *(__nv_bfloat162*)(stg + lr * RS + (8 * j + 2 * (lane % 4)) * 2) = __floats2bfloat162_rn(d[4 * j], d[4 * j + 1]);
      *(__nv_bfloat162*)(stg + (lr + 8) * RS + (8 * j + 2 * (lane % 4)) * 2) = __floats2bfloat162_rn(d[4 * j + 2], d[4 * j + 3]);
    }
    asm volatile("bar.sync 3, 64;" ::: "memory");
    __nv_bfloat16* ob = out + (size_t)(mt * 64 + 32 * r) * N + nt * BN;
    for (int c = t64; c < 32 * (BN / 8); c += 64) {
      const int rr = c / (BN / 8), ch = c % (BN / 8);
      *(uint4*)(ob + (size_t)rr * N + ch * 8) = *(const uint4*)(stg + rr * RS + ch * 16);
    }
    if constexpr (TM) { if (lane == 0) atomicMax(tst + blockIdx.x * 8 + 3, (unsigned long long)gtime()); }
    return;
  }
  if constexpr (CW > 1) {  // k-phases 1.. into k-phase 0, fragment order [region][q][tid]; the ring is free now
    float4* red = (float4*)sm;
    if (cw > 0) {
#pragma unroll
      for (int q = 0; q < Q; q++)
        red[(((cw - 1) * MW + mw) * Q + q) * 128 + tid] = make_float4(d[4 * q], d[4 * q + 1], d[4 * q + 2], d[4 * q + 3]);
    }
    asm volatile("bar.sync 1, %0;" :: "n"(128 * NWG) : "memory");
    if (cw > 0) return;
#pragma unroll
    for (int c = 1; c < CW; c++) {
#pragma unroll
      for (int q = 0; q < Q; q++) {
        const float4 v = red[(((c - 1) * MW + mw) * Q + q) * 128 + tid];
        d[4 * q] += v.x; d[4 * q + 1] += v.y; d[4 * q + 2] += v.z; d[4 * q + 3] += v.w;
      }
    }
  }
  if constexpr (TM) { if (threadIdx.x == 0) tst[blockIdx.x * 8 + 4] = gtime(); }
  const int warp = tid / 32, lane = tid % 32, gw = mw * 4 + warp;
  if constexpr (D > 0) {
    float4* fr = (float4*)ws + (size_t)(tile * 4 * MW + gw) * Q * 32 + lane;
    if (r == 1) {
#pragma unroll
      for (int q = 0; q < Q; q++) __stcg(fr + q * 32, make_float4(d[4 * q], d[4 * q + 1], d[4 * q + 2], d[4 * q + 3]));
      __threadfence();
      __syncwarp();
      if constexpr (TM) { if (lane == 0) atomicMax(tst + blockIdx.x * 8 + 5, (unsigned long long)gtime()); }
      if (lane == 0) atomicAdd(cnt + tile, 1);
      return;
    }
    if (lane == 0) {  // owner warps count their own calls on cnt[512 + tile]: generation g waits for 4 MW (g + 1) senders
      const int target = (atomicAdd(cnt + 512 + tile, 1) / (4 * MW) + 1) * (4 * MW);
      while (ld_acquire(cnt + tile) < target) { }
    }
    __syncwarp();
    (void)ld_acquire(cnt + tile);
    if constexpr (TM) { if (lane == 0) atomicMax(tst + blockIdx.x * 8 + 6, (unsigned long long)gtime()); }
#pragma unroll
    for (int q = 0; q < Q; q++) {
      const float4 v = __ldcg(fr + q * 32);
      d[4 * q] += v.x; d[4 * q + 1] += v.y; d[4 * q + 2] += v.z; d[4 * q + 3] += v.w;
    }
    if constexpr (TM) { if (lane == 0) atomicMax(tst + blockIdx.x * 8 + 7, (unsigned long long)gtime()); }
  } else if constexpr (SPLIT > 1) {
    constexpr int A = SPLIT * 4 * MW;  // arrivals per tile per call (every warp of every rank once)
    const int owner = gw / WPR;
    float4* slot0 = (float4*)ws + (size_t)((tile * 4 * MW + gw) * SPLIT) * Q * 32 + lane;
    if (owner != r) {
#pragma unroll
      for (int q = 0; q < Q; q++)
        __stcg(slot0 + (r * Q + q) * 32, make_float4(d[4 * q], d[4 * q + 1], d[4 * q + 2], d[4 * q + 3]));
      __threadfence();
      __syncwarp();
      if constexpr (TM) { if (lane == 0) atomicMax(tst + blockIdx.x * 8 + 5, (unsigned long long)gtime()); }
      if (lane == 0) atomicAdd(cnt + tile, 1);
      return;
    }
    if (lane == 0) {
      const int target = (atomicAdd(cnt + tile, 1) / A + 1) * A;
      while (ld_acquire(cnt + tile) < target) { }
    }
    __syncwarp();
    (void)ld_acquire(cnt + tile);
    if constexpr (TM) { if (lane == 0) atomicMax(tst + blockIdx.x * 8 + 6, (unsigned long long)gtime()); }
#pragma unroll
    for (int rr = 0; rr < SPLIT; rr++) {
      if (rr == r) continue;
#pragma unroll
      for (int q = 0; q < Q; q++) {
        const float4 v = __ldcg(slot0 + (rr * Q + q) * 32);
        d[4 * q] += v.x; d[4 * q + 1] += v.y; d[4 * q + 2] += v.z; d[4 * q + 3] += v.w;
      }
    }
    if constexpr (TM) { if (lane == 0) atomicMax(tst + blockIdx.x * 8 + 7, (unsigned long long)gtime()); }
  }
  // store BF16: fragment (j, h): row 16 * warp + lane / 4 + 8h of token block mw, cols 8j + 2 * (lane % 4) + {0, 1}
  const int row = mt * 64 * MW + mw * 64 + warp * 16 + lane / 4;
  __nv_bfloat16* o = out + (size_t)row * N + nt * BN + 2 * (lane % 4);
#pragma unroll
  for (int j = 0; j < BN / 8; j++) {
    *(__nv_bfloat162*)(o + 8 * j) = __floats2bfloat162_rn(d[4 * j], d[4 * j + 1]);
    *(__nv_bfloat162*)(o + 8 * N + 8 * j) = __floats2bfloat162_rn(d[4 * j + 2], d[4 * j + 3]);
  }
  if constexpr (TM) { if (lane == 0) atomicMax(tst + blockIdx.x * 8 + 3, (unsigned long long)gtime()); }
}

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)k * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t elem[2] = {1, 1};
  CUresult res = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)res);
  return m;
}
void go(const torch::Tensor& x, const torch::Tensor& wpk, torch::Tensor& out, torch::Tensor& ws, torch::Tensor& cnt,
        torch::Tensor& tst, int perm) {
  constexpr int ST = 64 * MW * 64 * 2 + BN * 64 * 2;
  const int smem = X == 1 ? S * ST + BN * 128 + (2 * S + 1) * 8 : S * ST + 2 * S * 8 + 1024;
  auto fn = kern;
  static bool init = false;
  if (!init) { C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); init = true; }
  const CUtensorMap tx = make_map(x.data_ptr(), M, 8192, 64 * MW);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((M / (64 * MW)) * (2304 / BN) * SPLIT);
  cfg.blockDim = dim3(128 * MW * CW + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = X == 1 ? 2 : 1;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (X == 0 || X == 3) ? 0 : 1;  // X 2: the X 0 kernel launched as clusters of 1 (scheduling A/B)
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, tx, (const uint8_t*)wpk.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
                                    (float*)ws.data_ptr(), (int*)cnt.data_ptr(), (unsigned long long*)tst.data_ptr(), perm));
}
}  // namespace
void run(torch::Tensor x, torch::Tensor wpk, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, torch::Tensor tst) {
  TORCH_CHECK(x.size(0) == M && x.size(1) == 8192 && x.is_contiguous() && x.data_ptr() != nullptr && ((uintptr_t)x.data_ptr()) % 16 == 0,
              "qkv_gate_m256: operands");
  go(x, wpk, out, ws, cnt, tst, 2);  // perm 2: rank-major block order
}

}  // namespace c_qkv_gate_m256

// ===== case pooler_m1: proj_bkz_sm<8, 9, 2, 3, 2, 2, 0, 0, 0> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_pooler_m1 {
constexpr int BN = 8;
constexpr int CS = 9;
constexpr int KC = 2;
constexpr int CWG = 3;
constexpr int SP = 2;
constexpr int NACC = 2;
constexpr int LEAN = 0;
constexpr int PRE = 0;
constexpr int FMT = 0;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t bg_mapa(const void* local, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}
// 16 bytes into another CTA's shared memory, completing on that CTA's mbarrier by byte count (no fence needed).
__device__ __forceinline__ void bg_st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bg_wait_cluster(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
// ---- bulk-fed swapped WGMMA engine ("bk"): see tools/make_bk_variant.py.
__device__ __forceinline__ void bk_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// ---- compressed bulk-fed swapped WGMMA engine ("bkz"), register-A form: see tools/make_bkz_variant.py, tools/bkz.py.
__device__ __forceinline__ uint32_t bkz_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Four BF16 words from four sign/mantissa bytes s and four exponent bytes e: w = sign << 15 | e << 7 | mantissa.
__device__ __forceinline__ void bkz_words(uint32_t s, uint32_t e, uint32_t& w01, uint32_t& w23) {
    const uint32_t lo = bkz_bitsel(e << 7, s, 0x80808080u);  // low bytes: e & 1, mantissa
    const uint32_t hi = bkz_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, e >> 1
    w01 = __byte_perm(lo, hi, 0x5140);
    w23 = __byte_perm(lo, hi, 0x7362);
}
// BKZ2b (dev/patch_bkz2b.py): eight elements' A-fragment words from their low bytes (loA: elements 0-3, loB: 4-7),
// their nibble word nw (bits 0-2 gA, 3 sB, 4-6 gB, 7 sA per byte) and the rows' high-byte bases c4 (bytes C', C', C'', C'').
__device__ __forceinline__ void bkz2b_words(uint32_t loA, uint32_t loB, uint32_t nw, uint32_t c4, uint32_t* f) {
    const uint32_t hiA = c4 + (nw & 0x87878787u);
    const uint32_t hiB = c4 + ((nw >> 4) & 0x07070707u) + ((nw << 4) & 0x80808080u);
    f[0] = __byte_perm(loA, hiA, 0x5140);
    f[1] = __byte_perm(loA, hiA, 0x7362);
    f[2] = __byte_perm(loB, hiB, 0x5140);
    f[3] = __byte_perm(loB, hiB, 0x7362);
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
template <int R> __device__ __forceinline__ void fence_frag(uint32_t* a) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
// One BKZ2 box (size bytes at cbox, shared memory) -> this thread's 16 A-fragment registers f[4 s + a]
// (thread t = 32 w + l of the consumer warpgroup; rows r0 = 16 w + l / 4 and r0 + 8).
__device__ __forceinline__ void bkz_decode_frag(const uint8_t* __restrict__ cbox, int size, uint32_t* f, int t) {
    const int l = t % 32, r0 = (t / 32) * 16 + l / 4;
    if (size == 8192) {  // raw box: the fragments verbatim
        const uint4* src = (const uint4*)(cbox + t * 64);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 v = src[j];
            f[4 * j] = v.x; f[4 * j + 1] = v.y; f[4 * j + 2] = v.z; f[4 * j + 3] = v.w;
        }
        return;
    }
    const uint32_t h0 = cbox[r0], h1 = cbox[r0 + 8];
    const uint4 s0 = *(const uint4*)(cbox + 64 + t * 32), s1 = *(const uint4*)(cbox + 64 + t * 32 + 16);
    const uint4 n = *(const uint4*)(cbox + 64 + 4096 + t * 16);
    const uint32_t b4 = __byte_perm(h0, h1, 0x4400);  // bytes h0, h0, h1, h1: words 0, 1 (4, 5) row r0, 2, 3 (6, 7) row r0 + 8
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const uint32_t nw[4] = {n.x, n.y, n.z, n.w};
    {
#pragma unroll
        for (int s = 0; s < 4; s++) {
            bkz_words(sw[2 * s], b4 - (nw[s] & 0x0F0F0F0Fu), f[4 * s], f[4 * s + 1]);
            bkz_words(sw[2 * s + 1], b4 - ((nw[s] >> 4) & 0x0F0F0F0Fu), f[4 * s + 2], f[4 * s + 3]);
        }
    }
    if (size != 6208) {  // raw rows: this thread's words of a raw row come from the raw area (k order)
        if (h0 >= 0xC0u) {
            const uint8_t* rr = cbox + 6208 + (h0 - 0xC0u) * 128 + 4 * (l % 4);
#pragma unroll
            for (int s = 0; s < 4; s++) { f[4 * s] = *(const uint32_t*)(rr + 32 * s); f[4 * s + 2] = *(const uint32_t*)(rr + 32 * s + 16); }
        }
        if (h1 >= 0xC0u) {
            const uint8_t* rr = cbox + 6208 + (h1 - 0xC0u) * 128 + 4 * (l % 4);
#pragma unroll
            for (int s = 0; s < 4; s++) { f[4 * s + 1] = *(const uint32_t*)(rr + 32 * s); f[4 * s + 3] = *(const uint32_t*)(rr + 32 * s + 16); }
        }
    }
}
// the largest x ring (cs .. xs slots) that fits beside the weight ring and the rest of shared memory
__host__ __device__ constexpr int bkz_xs_fit(int cs, int fixed, int xb, int xs) {
    return fixed + xs * (xb + 8) <= 227 * 1024 || xs <= cs ? xs : bkz_xs_fit(cs, fixed, xb, xs - 1);
}
struct BkzShape {
    static constexpr int UNITS = 4;                           // 16-row x BN units (one per consumer warp), all owned by rank SP - 1
    static constexpr int UNIT_FLOATS = 16 * BN;
    static constexpr int RECV = SP > 1 ? (SP - 1) * UNITS * UNIT_FLOATS * 4 : 0;
    static constexpr int CB = KC * 8192;                      // compressed capacity per stage (a raw box is 8 KB)
    static constexpr int XB = KC * BN * 128;                  // x per stage
    static constexpr int CSLOT = CB;                          // weight slot: freed once decoded
    static constexpr int OP_ = 128 + 16;
    static constexpr int REST = ((BN * OP_ + 1023) / 1024) * 1024 + (CWG - 1) * 128 * (BN / 2) * 4 +
                                (SP > 1 ? (SP - 1) * 4 * 16 * BN * 4 : 0) + (2 * CS + 1) * 8 +
                                ((CS * KC * 4 + 7) / 8) * 8 + 520;  // the rest of smem_bytes at K = 8192
    static constexpr int XS = bkz_xs_fit(CS, CS * CB + REST, XB, CS + CWG);  // x slots: held until their WGMMAs retire
    static constexpr int CRING = CS * CSLOT + XS * XB;
    static constexpr int OP = 128 + 16;                       // staged BF16 token row pitch (64 columns + 16 bytes)
    static constexpr int OUT_STAGE = ((BN * OP + 1023) / 1024) * 1024;
    static constexpr int THREADS = 128 * CWG + 32;
    static constexpr int RED = (CWG - 1) * 128 * (BN / 2) * 4;  // the other warpgroups' FP32 partials
    static constexpr int SIZES = ((CS * KC * 4 + 7) / 8) * 8;  // int32 box sizes per slot (producer-written)
    static __host__ __device__ constexpr int smem_bytes(int K) {
        return CRING + OUT_STAGE + RED + RECV + (2 * CS + 1 + XS) * 8 + SIZES + ((K / 64 + 1) * 4 + 7) / 8 * 8;
    }
};
// Threads 0..128 CWG - 1: the consumer warpgroups (W rows 64 rt.., BN tokens; warpgroup g runs stages g, g + CWG, ...);
// the last warp: the producer (one thread issues).
struct BkzFirst { int32_t o0[160]; };
// per CTA (rt SP + ks): byte offset of its first box (prepare)
struct BkzPre { int32_t o[160 * 37]; };
__device__ __forceinline__ void bkz_expect_tx(uint64_t* bar, uint32_t bytes) {  // expect bytes, no arrive
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

// proj_bkz on stage-major boxes (prepare: bkz_stage_major): `off` holds per-CTA stage tables [CTA][stage][KC box
// starts, stage end] instead of the boxes' offsets; everything else as proj_bkz.
__global__ void __launch_bounds__(128 * CWG + 32, 1) kern(const uint8_t* __restrict__ wz, const int32_t* __restrict__ off,
                                                              const __grid_constant__ BkzFirst first,
                                                              const __grid_constant__ CUtensorMap tx,
                                                              __nv_bfloat16* __restrict__ out, int M, int Nout, int K) {
    using G = BkzShape;
    static_assert(CS % CWG == 0 && CS >= 2 * CWG, "a ring slot must always belong to one consumer warpgroup (phase order)");
    static_assert(CWG >= 1 && CWG <= 4 && (KC == 1 || KC == 2) && 4 * KC % NACC == 0, "bkz instance");
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* ostage = smem + G::CRING;
    float* red = (float*)(ostage + G::OUT_STAGE);
    float* recv = (float*)((uint8_t*)red + G::RED);
    uint64_t* cfull = (uint64_t*)((uint8_t*)recv + G::RECV);
    uint64_t* cempty = cfull + CS;
    uint64_t* rbar = cempty + CS;
    uint64_t* xempty = rbar + 1;                                // x slots: free once their WGMMAs retired
    int32_t* sizes = (int32_t*)(xempty + G::XS);
    int32_t* soff = (int32_t*)((uint8_t*)sizes + G::SIZES);  // this CTA's stage table (NS (KC + 1) entries)
    uint8_t* xring = smem + CS * G::CSLOT;                      // x tile of stage i: slot i % XS

    const int rt = blockIdx.x, ks = SP > 1 ? blockIdx.z : 0;  // ks == %cluster_ctarank: the cluster is (1, 1, SP)
    const int KT = K / 64, NSA = KT / KC;                       // stages over all of K
    const int st0 = SP > 1 ? ks * NSA / SP : 0;                 // this rank's first stage
    const int NS = SP > 1 ? (ks + 1) * NSA / SP - st0 : NSA;    // stages this CTA runs
    if (threadIdx.x == 128 * CWG) {  // the producer: barriers, then stage 0 before any dependent load
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < CS; s++) { mbar_init(cfull + s, 1); mbar_init(cempty + s, 4); }  // one arrive per warp
        for (int s = 0; s < G::XS; s++) mbar_init(xempty + s, 1);
        if (SP > 1) {  // the last rank's: completes once every byte the other ranks push into it has landed
            mbar_init(rbar, 1);
            mbar_expect_tx(rbar, (uint32_t)(ks == SP - 1 ? (SP - 1) * G::UNITS * G::UNIT_FLOATS * 4 : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // stage 0: KC raw-box sizes from the first box (an upper bound on its packed boxes; the buffer is padded);
        // its box sizes and the arrive follow once the offsets are in shared memory
        {
        bkz_expect_tx(cfull, KC * 8192 + G::XB);
        bk_bulk_g2s(smem, wz + first.o0[rt * SP + ks], KC * 8192, cfull);
#pragma unroll
        for (int j = 0; j < KC; j++) tma_2d(xring + j * BN * 128, &tx, (st0 * KC + j) * 64, 0, cfull);
        }
    }
    {   // the CTA's stage table, once, into shared memory: per stage its KC box starts and its end
        const int TBL = (NSA + SP - 1) / SP * (KC + 1);
        const int32_t* boff = off + (size_t)(rt * SP + ks) * TBL;
        for (int e = threadIdx.x; e < NS * (KC + 1); e += blockDim.x) soff[e] = boff[e];
    }
    __syncthreads();
    
    if (SP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if (threadIdx.x >= 128 * CWG) {
        if (threadIdx.x == 128 * CWG) {
            for (int i = PRE ? (NS < (CS < PRE ? CS : PRE) ? NS : (CS < PRE ? CS : PRE)) : 0; i < NS; i++) {
                const int s = i % CS;
                if (i >= CS) mbar_wait(cempty + s, ((i / CS) - 1) & 1);
                const int xs = i % G::XS;
                if (i >= G::XS) mbar_wait(xempty + xs, ((i / G::XS) - 1) & 1);
                uint8_t* cst = smem + s * G::CSLOT;
                const int kb = i;
                const int32_t o0 = soff[kb * (KC + 1)];
#pragma unroll
                for (int j = 0; j < KC; j++) sizes[s * KC + j] = soff[kb * (KC + 1) + j + 1] - soff[kb * (KC + 1) + j];
                const uint32_t bytes = (uint32_t)(soff[kb * (KC + 1) + KC] - o0);
                if (!PRE && i == 0) {  // issued at entry: its sizes are written, now the arrive
                    mbar_arrive(cfull);
                    continue;
                }
                mbar_expect_tx(cfull + s, bytes + G::XB);
                bk_bulk_g2s(cst, wz + o0, bytes, cfull + s);
#pragma unroll
                for (int j = 0; j < KC; j++) tma_2d(xring + xs * G::XB + j * BN * 128, &tx, ((st0 + i) * KC + j) * 64, 0, cfull + s);
            }
        }
        return;
    }
    const int g = threadIdx.x / 128, t = threadIdx.x % 128;
    float accs[NACC][BN / 2];
#pragma unroll
    for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < BN / 2; i++) accs[a][i] = 0.f;
    uint32_t frag[2][KC * 16];  // double-buffered A fragments: stage i decodes into frag[i % 2]
    {
        auto stage = [&](int i, uint32_t* f) {
            const int s = i % CS;
            mbar_wait(cfull + s, (i / CS) & 1);
            const uint8_t* cst = smem + s * G::CSLOT;
            int co = 0;
    #pragma unroll
            for (int j = 0; j < KC; j++) {
                const int size = sizes[s * KC + j];
                bkz_decode_frag(cst + co, size, f + 16 * j, t);
                co += size;
            }
            fence_frag<KC * 16>(f);
            // the weight slot is decoded into registers: free it now (one arrive per warp)
            __syncwarp();
            if (t % 32 == 0 && i + CS < NS) mbar_arrive(cempty + s);
            // The previous stage's WGMMAs (issued before this decode, far shorter than it) are done: free its x slot.
    #pragma unroll
            for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
            for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
            if (i >= CWG && t == 0 && i - CWG + G::XS < NS) mbar_arrive(xempty + (i - CWG) % G::XS);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            const uint8_t* xst = xring + (i % G::XS) * G::XB;
    #pragma unroll
            for (int j = 0; j < KC; j++) {
                const uint64_t db = gmma_desc(xst + j * BN * 128);
    #pragma unroll
                for (int k = 0; k < 4; k++) wgmma_rs(accs[(j * 4 + k) % NACC], f + 16 * j + 4 * k, db + 2 * k, 1);
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
            for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
        };
        int i = g;
        for (; i + CWG < NS; i += 2 * CWG) {
            stage(i, frag[0]);
            fence_frag<KC * 16>(frag[1]);
            stage(i + CWG, frag[1]);
            fence_frag<KC * 16>(frag[0]);
        }
        if (i < NS) stage(i, frag[0]);
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    fence_frag<KC * 16>(frag[0]);
    fence_frag<KC * 16>(frag[1]);
#pragma unroll
    for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
    float* acc = accs[0];
#pragma unroll
    for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int q = 0; q < BN / 2; q++) acc[q] += accs[a][q];
    if (CWG > 1) {  // the other warpgroups' partials into warpgroup 0 ([warpgroup - 1][q][thread]: conflict-free)
        if (g > 0) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) red[((g - 1) * (BN / 2) + q) * 128 + t] = acc[q];
        }
        asm volatile("bar.sync 2, %0;" :: "r"(128 * CWG) : "memory");
        if (g > 0) return;
        for (int p = 0; p < CWG - 1; p++) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) acc[q] += red[(p * (BN / 2) + q) * 128 + t];
        }
    }
    const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
    const int unit = w;
    if (SP > 1) {
        // Split-K through DSMEM: every rank but the last pushes its FP32 accumulators into the last rank's receive
        // buffer (st.async, completing on its rbar by byte count) and is done; the last rank (the most stages when
        // the split is uneven) adds them and stores every column, so no exchange follows its own loop.
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        constexpr int q = SP - 1;
        if (ks != q) {
            const int slot = ks * G::UNITS + unit;
            const uint32_t rdst = bg_mapa(recv + slot * G::UNIT_FLOATS + l * 4, q), rb = bg_mapa(rbar, q);
#pragma unroll
            for (int j4 = 0; j4 < BN / 8; j4++)
                bg_st_async4(rdst + j4 * 512, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            return;
        }
        bg_wait_cluster(rbar, 0);
        {
            for (int p = 0; p < SP - 1; p++) {
                const float* src = recv + (p * G::UNITS + unit) * G::UNIT_FLOATS + l * 4;
#pragma unroll
                for (int j4 = 0; j4 < BN / 8; j4++) {
                    const float4 v = *(const float4*)(src + j4 * 128);
                    acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
                }
            }
        }
    }
    // acc[4j + q] (warp w, lane l): W row 16 w + l / 4 (+8 for q >= 2) = output column, token 8 j + 2 (l % 4) + (q & 1).
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            *(__nv_bfloat16*)(ostage + (8 * j + 2 * (l % 4) + (q & 1)) * G::OP + (16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                __float2bfloat16(acc[4 * j + q]);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int col0 = rt * 64;
#pragma unroll 4
    for (int e = threadIdx.x; e < BN * 8; e += 128) {
        const int tok = e / 8, ch = e % 8;
        if (tok < M)
            *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(ostage + tok * G::OP + ch * 16);
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}
// proj_bkz_sm's stage table is longer than proj_bkz's offsets: (K / 64 / KC) (KC + 1) + 1 entries instead of K / 64 + 1
static int bkz_sm_extra(int K, int KC) { return ((K / 64 / KC * (KC + 1) + 1) * 4 + 7) / 8 * 8 - ((K / 64 + 1) * 4 + 7) / 8 * 8; }

// host launcher (from BKZ_SM_LAUNCHF: grid (N / 64, 1, SP), cluster (1, 1, SP), the CTAs' first-box offsets as a
// kernel parameter)
void run(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 4096, K = 8192;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 1 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                off.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == Nout, "pooler_m1: operands");
    TORCH_CHECK(first.numel() == (Nout / 64) * SP && first.device().is_cpu() && first.scalar_type() == at::kInt,
                "pooler_m1: first offsets");
    const int smem = BkzShape::smem_bytes(K) + bkz_sm_extra(K, KC);
    static bool attr_ = false;
    if (!attr_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    BkzFirst p = {};
    for (int i = 0; i < (Nout / 64) * SP; i++) p.o0[i] = first.data_ptr<int32_t>()[i];
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, BN);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Nout / 64, 1, SP);
    cfg.blockDim = dim3(BkzShape::THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = SP;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (const int32_t*)off.data_ptr(), p, tx,
                                      (__nv_bfloat16*)out.data_ptr(), M, Nout, K));
}

}  // namespace c_pooler_m1

// ===== case pooler_m8: proj_bkz_sm<8, 9, 2, 3, 2, 2, 2, 0, 0> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_pooler_m8 {
constexpr int BN = 8;
constexpr int CS = 9;
constexpr int KC = 2;
constexpr int CWG = 3;
constexpr int SP = 2;
constexpr int NACC = 2;
constexpr int LEAN = 2;
constexpr int PRE = 0;
constexpr int FMT = 0;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t bg_mapa(const void* local, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}
// 16 bytes into another CTA's shared memory, completing on that CTA's mbarrier by byte count (no fence needed).
__device__ __forceinline__ void bg_st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bg_wait_cluster(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
// ---- bulk-fed swapped WGMMA engine ("bk"): see tools/make_bk_variant.py.
__device__ __forceinline__ void bk_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// ---- compressed bulk-fed swapped WGMMA engine ("bkz"), register-A form: see tools/make_bkz_variant.py, tools/bkz.py.
__device__ __forceinline__ uint32_t bkz_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Four BF16 words from four sign/mantissa bytes s and four exponent bytes e: w = sign << 15 | e << 7 | mantissa.
__device__ __forceinline__ void bkz_words(uint32_t s, uint32_t e, uint32_t& w01, uint32_t& w23) {
    const uint32_t lo = bkz_bitsel(e << 7, s, 0x80808080u);  // low bytes: e & 1, mantissa
    const uint32_t hi = bkz_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, e >> 1
    w01 = __byte_perm(lo, hi, 0x5140);
    w23 = __byte_perm(lo, hi, 0x7362);
}
// BKZ2b (dev/patch_bkz2b.py): eight elements' A-fragment words from their low bytes (loA: elements 0-3, loB: 4-7),
// their nibble word nw (bits 0-2 gA, 3 sB, 4-6 gB, 7 sA per byte) and the rows' high-byte bases c4 (bytes C', C', C'', C'').
__device__ __forceinline__ void bkz2b_words(uint32_t loA, uint32_t loB, uint32_t nw, uint32_t c4, uint32_t* f) {
    const uint32_t hiA = c4 + (nw & 0x87878787u);
    const uint32_t hiB = c4 + ((nw >> 4) & 0x07070707u) + ((nw << 4) & 0x80808080u);
    f[0] = __byte_perm(loA, hiA, 0x5140);
    f[1] = __byte_perm(loA, hiA, 0x7362);
    f[2] = __byte_perm(loB, hiB, 0x5140);
    f[3] = __byte_perm(loB, hiB, 0x7362);
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
template <int R> __device__ __forceinline__ void fence_frag(uint32_t* a) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
// ---- lean bkz consumer helpers (dev/patch_bkz_percase.py): 32-bit shared addresses, pinned thread constants
__device__ __forceinline__ uint32_t bkl_pin(uint32_t v) {  // an opaque copy: ptxas keeps it, cannot recompute it
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u8(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint2 bkl_v2(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint4 bkl_v4(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void bkl_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bkl_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// ---- fused two-box decode (dev/patch_bkz_fuse2.py): both boxes' shared loads first, straight-line decode, then the
// rare raw-box / raw-row patches; same output as bkz_decode_frag_a on each box
__device__ __forceinline__ void bkz_words_box_a(uint32_t h0, uint32_t h1, uint4 s0, uint4 s1, uint4 n, uint32_t* f) {
    const uint32_t b4 = __byte_perm(h0, h1, 0x4400);
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const uint32_t nw[4] = {n.x, n.y, n.z, n.w};
    {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            bkz_words(sw[2 * q], b4 - (nw[q] & 0x0F0F0F0Fu), f[4 * q], f[4 * q + 1]);
            bkz_words(sw[2 * q + 1], b4 - ((nw[q] >> 4) & 0x0F0F0F0Fu), f[4 * q + 2], f[4 * q + 3]);
        }
    }
}
__device__ __forceinline__ void bkz_patch_a(uint32_t cbox, int size, uint32_t h0, uint32_t h1, uint32_t* f,
                                            uint32_t o_raw, uint32_t o_rawbox) {
    if (size == 8192) {  // raw box: the fragments verbatim
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 v = bkl_v4(cbox + o_rawbox + 16 * j);
            f[4 * j] = v.x; f[4 * j + 1] = v.y; f[4 * j + 2] = v.z; f[4 * j + 3] = v.w;
        }
        return;
    }
    if (h0 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h0 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q] = bkl_u32(rr + 32 * q); f[4 * q + 2] = bkl_u32(rr + 32 * q + 16); }
    }
    if (h1 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h1 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q + 1] = bkl_u32(rr + 32 * q); f[4 * q + 3] = bkl_u32(rr + 32 * q + 16); }
    }
}
__device__ __forceinline__ void bkz_decode2_a(uint32_t c0, int sz0, int sz1, uint32_t* f, uint32_t o_hdr, uint32_t o_s,
                                              uint32_t o_n, uint32_t o_raw, uint32_t o_rawbox) {
    const uint32_t c1 = c0 + (uint32_t)sz0;
    const uint32_t h00 = bkl_u8(c0 + o_hdr), h01 = bkl_u8(c0 + o_hdr + 8);
    const uint32_t h10 = bkl_u8(c1 + o_hdr), h11 = bkl_u8(c1 + o_hdr + 8);
    const uint4 s00 = bkl_v4(c0 + o_s), s01 = bkl_v4(c0 + o_s + 16), n0 = bkl_v4(c0 + o_n);
    const uint4 s10 = bkl_v4(c1 + o_s), s11 = bkl_v4(c1 + o_s + 16), n1 = bkl_v4(c1 + o_n);
    bkz_words_box_a(h00, h01, s00, s01, n0, f);
    bkz_words_box_a(h10, h11, s10, s11, n1, f + 16);
    if (sz0 != 6208) bkz_patch_a(c0, sz0, h00, h01, f, o_raw, o_rawbox);  // warpgroup-uniform branch (box sizes)
    if (sz1 != 6208) bkz_patch_a(c1, sz1, h10, h11, f + 16, o_raw, o_rawbox);
}
// the largest x ring (cs .. xs slots) that fits beside the weight ring and the rest of shared memory
__host__ __device__ constexpr int bkz_xs_fit(int cs, int fixed, int xb, int xs) {
    return fixed + xs * (xb + 8) <= 227 * 1024 || xs <= cs ? xs : bkz_xs_fit(cs, fixed, xb, xs - 1);
}
struct BkzShape {
    static constexpr int UNITS = 4;                           // 16-row x BN units (one per consumer warp), all owned by rank SP - 1
    static constexpr int UNIT_FLOATS = 16 * BN;
    static constexpr int RECV = SP > 1 ? (SP - 1) * UNITS * UNIT_FLOATS * 4 : 0;
    static constexpr int CB = KC * 8192;                      // compressed capacity per stage (a raw box is 8 KB)
    static constexpr int XB = KC * BN * 128;                  // x per stage
    static constexpr int CSLOT = CB;                          // weight slot: freed once decoded
    static constexpr int OP_ = 128 + 16;
    static constexpr int REST = ((BN * OP_ + 1023) / 1024) * 1024 + (CWG - 1) * 128 * (BN / 2) * 4 +
                                (SP > 1 ? (SP - 1) * 4 * 16 * BN * 4 : 0) + (2 * CS + 1) * 8 +
                                ((CS * KC * 4 + 7) / 8) * 8 + 520;  // the rest of smem_bytes at K = 8192
    static constexpr int XS = bkz_xs_fit(CS, CS * CB + REST, XB, CS + CWG);  // x slots: held until their WGMMAs retire
    static constexpr int CRING = CS * CSLOT + XS * XB;
    static constexpr int OP = 128 + 16;                       // staged BF16 token row pitch (64 columns + 16 bytes)
    static constexpr int OUT_STAGE = ((BN * OP + 1023) / 1024) * 1024;
    static constexpr int THREADS = 128 * CWG + 32;
    static constexpr int RED = (CWG - 1) * 128 * (BN / 2) * 4;  // the other warpgroups' FP32 partials
    static constexpr int SIZES = ((CS * KC * 4 + 7) / 8) * 8;  // int32 box sizes per slot (producer-written)
    static __host__ __device__ constexpr int smem_bytes(int K) {
        return CRING + OUT_STAGE + RED + RECV + (2 * CS + 1 + XS) * 8 + SIZES + ((K / 64 + 1) * 4 + 7) / 8 * 8;
    }
};
// Threads 0..128 CWG - 1: the consumer warpgroups (W rows 64 rt.., BN tokens; warpgroup g runs stages g, g + CWG, ...);
// the last warp: the producer (one thread issues).
struct BkzFirst { int32_t o0[160]; };
// per CTA (rt SP + ks): byte offset of its first box (prepare)
struct BkzPre { int32_t o[160 * 37]; };
__device__ __forceinline__ void bkz_expect_tx(uint64_t* bar, uint32_t bytes) {  // expect bytes, no arrive
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

// proj_bkz on stage-major boxes (prepare: bkz_stage_major): `off` holds per-CTA stage tables [CTA][stage][KC box
// starts, stage end] instead of the boxes' offsets; everything else as proj_bkz.
__global__ void __launch_bounds__(128 * CWG + 32, 1) kern(const uint8_t* __restrict__ wz, const int32_t* __restrict__ off,
                                                              const __grid_constant__ BkzFirst first,
                                                              const __grid_constant__ CUtensorMap tx,
                                                              __nv_bfloat16* __restrict__ out, int M, int Nout, int K) {
    using G = BkzShape;
    static_assert(CS % CWG == 0 && CS >= 2 * CWG, "a ring slot must always belong to one consumer warpgroup (phase order)");
    static_assert(CWG >= 1 && CWG <= 4 && (KC == 1 || KC == 2) && 4 * KC % NACC == 0, "bkz instance");
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* ostage = smem + G::CRING;
    float* red = (float*)(ostage + G::OUT_STAGE);
    float* recv = (float*)((uint8_t*)red + G::RED);
    uint64_t* cfull = (uint64_t*)((uint8_t*)recv + G::RECV);
    uint64_t* cempty = cfull + CS;
    uint64_t* rbar = cempty + CS;
    uint64_t* xempty = rbar + 1;                                // x slots: free once their WGMMAs retired
    int32_t* sizes = (int32_t*)(xempty + G::XS);
    int32_t* soff = (int32_t*)((uint8_t*)sizes + G::SIZES);  // this CTA's stage table (NS (KC + 1) entries)
    uint8_t* xring = smem + CS * G::CSLOT;                      // x tile of stage i: slot i % XS

    const int rt = blockIdx.x, ks = SP > 1 ? blockIdx.z : 0;  // ks == %cluster_ctarank: the cluster is (1, 1, SP)
    const int KT = K / 64, NSA = KT / KC;                       // stages over all of K
    const int st0 = SP > 1 ? ks * NSA / SP : 0;                 // this rank's first stage
    const int NS = SP > 1 ? (ks + 1) * NSA / SP - st0 : NSA;    // stages this CTA runs
    if (threadIdx.x == 128 * CWG) {  // the producer: barriers, then stage 0 before any dependent load
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < CS; s++) { mbar_init(cfull + s, 1); mbar_init(cempty + s, 4); }  // one arrive per warp
        for (int s = 0; s < G::XS; s++) mbar_init(xempty + s, 1);
        if (SP > 1) {  // the last rank's: completes once every byte the other ranks push into it has landed
            mbar_init(rbar, 1);
            mbar_expect_tx(rbar, (uint32_t)(ks == SP - 1 ? (SP - 1) * G::UNITS * G::UNIT_FLOATS * 4 : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // stage 0: KC raw-box sizes from the first box (an upper bound on its packed boxes; the buffer is padded);
        // its box sizes and the arrive follow once the offsets are in shared memory
        {
        bkz_expect_tx(cfull, KC * 8192 + G::XB);
        bk_bulk_g2s(smem, wz + first.o0[rt * SP + ks], KC * 8192, cfull);
#pragma unroll
        for (int j = 0; j < KC; j++) tma_2d(xring + j * BN * 128, &tx, (st0 * KC + j) * 64, 0, cfull);
        }
    }
    {   // the CTA's stage table, once, into shared memory: per stage its KC box starts and its end
        const int TBL = (NSA + SP - 1) / SP * (KC + 1);
        const int32_t* boff = off + (size_t)(rt * SP + ks) * TBL;
        for (int e = threadIdx.x; e < NS * (KC + 1); e += blockDim.x) soff[e] = boff[e];
    }
    __syncthreads();
    
    if (SP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if (threadIdx.x >= 128 * CWG) {
        if (threadIdx.x == 128 * CWG) {
            for (int i = PRE ? (NS < (CS < PRE ? CS : PRE) ? NS : (CS < PRE ? CS : PRE)) : 0; i < NS; i++) {
                const int s = i % CS;
                if (i >= CS) mbar_wait(cempty + s, ((i / CS) - 1) & 1);
                const int xs = i % G::XS;
                if (i >= G::XS) mbar_wait(xempty + xs, ((i / G::XS) - 1) & 1);
                uint8_t* cst = smem + s * G::CSLOT;
                const int kb = i;
                const int32_t o0 = soff[kb * (KC + 1)];
#pragma unroll
                for (int j = 0; j < KC; j++) sizes[s * KC + j] = soff[kb * (KC + 1) + j + 1] - soff[kb * (KC + 1) + j];
                const uint32_t bytes = (uint32_t)(soff[kb * (KC + 1) + KC] - o0);
                if (!PRE && i == 0) {  // issued at entry: its sizes are written, now the arrive
                    mbar_arrive(cfull);
                    continue;
                }
                mbar_expect_tx(cfull + s, bytes + G::XB);
                bk_bulk_g2s(cst, wz + o0, bytes, cfull + s);
#pragma unroll
                for (int j = 0; j < KC; j++) tma_2d(xring + xs * G::XB + j * BN * 128, &tx, ((st0 + i) * KC + j) * 64, 0, cfull + s);
            }
        }
        return;
    }
    const int g = threadIdx.x / 128, t = threadIdx.x % 128;
    float accs[NACC][BN / 2];
#pragma unroll
    for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < BN / 2; i++) accs[a][i] = 0.f;
    uint32_t frag[2][KC * 16];  // double-buffered A fragments: stage i decodes into frag[i % 2]
    {
        // lean stage loop (LEAN 1: per-warpgroup instances, LEAN 2: one copy): uniform slot / phase / x-slot counters
        // stepped by CWG (CS % CWG == 0), 32-bit shared addresses, pinned per-thread box offsets.
        const uint32_t a_ring = smem_u32(smem), a_cfull = smem_u32(cfull), a_cempty = smem_u32(cempty);
        const uint32_t a_xempty = smem_u32(xempty), a_sizes = smem_u32(sizes);
        const uint32_t dlo0 = (uint32_t)gmma_desc(xring);  // descriptor low word of x slot 0 (high word 0x40000040)
        const uint32_t o_hdr = bkl_pin((uint32_t)((t / 32) * 16 + (t % 32) / 4)), o_s = bkl_pin(64u + 32u * (uint32_t)t);
        const uint32_t o_n = bkl_pin(64u + 4096u + 16u * (uint32_t)t), o_raw = bkl_pin(6208u + 4u * (uint32_t)(t % 4));
        const uint32_t o_rawbox = bkl_pin(64u * (uint32_t)t);
        auto run = [&](const int GG) {
            int cs = GG, cph = 0, xsl = GG, xprev = 0;
            auto stage = [&](int i, uint32_t* f) {
                bkl_wait(a_cfull + 8u * (uint32_t)cs, (uint32_t)cph);
                const uint32_t cst = a_ring + (uint32_t)cs * (uint32_t)G::CSLOT;
                int sz[KC];
                {
                    const uint2 v = bkl_v2(a_sizes + 8u * (uint32_t)cs);
                    sz[0] = (int)v.x;
                    sz[1] = (int)v.y;
                }
                {  // both boxes' loads first (dev/patch_bkz_fuse2.py)
                    bkz_decode2_a(cst, sz[0], sz[1], f, o_hdr, o_s, o_n, o_raw, o_rawbox);
                }
                fence_frag<KC * 16>(f);
                // the weight slot is decoded into registers: free it now (one arrive per warp)
                __syncwarp();
                if (t % 32 == 0 && i + CS < NS) bkl_arrive(a_cempty + 8u * (uint32_t)cs);
                // The previous stage's WGMMAs (issued before this decode, far shorter than it) are done: free its x slot.
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                if (i >= CWG && t == 0 && i - CWG + G::XS < NS) bkl_arrive(a_xempty + 8u * (uint32_t)xprev);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                const uint32_t dlo = dlo0 + (((uint32_t)xsl * (uint32_t)G::XB) >> 4);
    #pragma unroll
                for (int j = 0; j < KC; j++) {
    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const uint64_t db = ((uint64_t)0x40000040u << 32) | (uint64_t)(dlo + (uint32_t)((j * BN * 128) >> 4) + 2u * k);
                        wgmma_rs(accs[(j * 4 + k) % NACC], f + 16 * j + 4 * k, db, 1);
                    }
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                xprev = xsl;
                cs += CWG;
                if (cs >= CS) { cs -= CS; cph ^= 1; }
                xsl += CWG;
                if (xsl >= G::XS) xsl -= G::XS;
            };
            int i = GG;
            for (; i + CWG < NS; i += 2 * CWG) {
                stage(i, frag[0]);
                fence_frag<KC * 16>(frag[1]);
                stage(i + CWG, frag[1]);
                fence_frag<KC * 16>(frag[0]);
            }
            if (i < NS) stage(i, frag[0]);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        };
        {
            run(g);
        }
    }
    fence_frag<KC * 16>(frag[0]);
    fence_frag<KC * 16>(frag[1]);
#pragma unroll
    for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
    float* acc = accs[0];
#pragma unroll
    for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int q = 0; q < BN / 2; q++) acc[q] += accs[a][q];
    if (CWG > 1) {  // the other warpgroups' partials into warpgroup 0 ([warpgroup - 1][q][thread]: conflict-free)
        if (g > 0) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) red[((g - 1) * (BN / 2) + q) * 128 + t] = acc[q];
        }
        asm volatile("bar.sync 2, %0;" :: "r"(128 * CWG) : "memory");
        if (g > 0) return;
        for (int p = 0; p < CWG - 1; p++) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) acc[q] += red[(p * (BN / 2) + q) * 128 + t];
        }
    }
    const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
    const int unit = w;
    if (SP > 1) {
        // Split-K through DSMEM: every rank but the last pushes its FP32 accumulators into the last rank's receive
        // buffer (st.async, completing on its rbar by byte count) and is done; the last rank (the most stages when
        // the split is uneven) adds them and stores every column, so no exchange follows its own loop.
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        constexpr int q = SP - 1;
        if (ks != q) {
            const int slot = ks * G::UNITS + unit;
            const uint32_t rdst = bg_mapa(recv + slot * G::UNIT_FLOATS + l * 4, q), rb = bg_mapa(rbar, q);
#pragma unroll
            for (int j4 = 0; j4 < BN / 8; j4++)
                bg_st_async4(rdst + j4 * 512, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            return;
        }
        bg_wait_cluster(rbar, 0);
        {
            for (int p = 0; p < SP - 1; p++) {
                const float* src = recv + (p * G::UNITS + unit) * G::UNIT_FLOATS + l * 4;
#pragma unroll
                for (int j4 = 0; j4 < BN / 8; j4++) {
                    const float4 v = *(const float4*)(src + j4 * 128);
                    acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
                }
            }
        }
    }
    // acc[4j + q] (warp w, lane l): W row 16 w + l / 4 (+8 for q >= 2) = output column, token 8 j + 2 (l % 4) + (q & 1).
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            *(__nv_bfloat16*)(ostage + (8 * j + 2 * (l % 4) + (q & 1)) * G::OP + (16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                __float2bfloat16(acc[4 * j + q]);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int col0 = rt * 64;
#pragma unroll 4
    for (int e = threadIdx.x; e < BN * 8; e += 128) {
        const int tok = e / 8, ch = e % 8;
        if (tok < M)
            *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(ostage + tok * G::OP + ch * 16);
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}
// proj_bkz_sm's stage table is longer than proj_bkz's offsets: (K / 64 / KC) (KC + 1) + 1 entries instead of K / 64 + 1
static int bkz_sm_extra(int K, int KC) { return ((K / 64 / KC * (KC + 1) + 1) * 4 + 7) / 8 * 8 - ((K / 64 + 1) * 4 + 7) / 8 * 8; }

// host launcher (from BKZ_SM_LAUNCHF: grid (N / 64, 1, SP), cluster (1, 1, SP), the CTAs' first-box offsets as a
// kernel parameter)
void run(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 4096, K = 8192;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 8 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                off.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == Nout, "pooler_m8: operands");
    TORCH_CHECK(first.numel() == (Nout / 64) * SP && first.device().is_cpu() && first.scalar_type() == at::kInt,
                "pooler_m8: first offsets");
    const int smem = BkzShape::smem_bytes(K) + bkz_sm_extra(K, KC);
    static bool attr_ = false;
    if (!attr_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    BkzFirst p = {};
    for (int i = 0; i < (Nout / 64) * SP; i++) p.o0[i] = first.data_ptr<int32_t>()[i];
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, BN);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Nout / 64, 1, SP);
    cfg.blockDim = dim3(BkzShape::THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = SP;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (const int32_t*)off.data_ptr(), p, tx,
                                      (__nv_bfloat16*)out.data_ptr(), M, Nout, K));
}

}  // namespace c_pooler_m8

// ===== case pooler_m16: proj_bkz_sm<16, 9, 2, 3, 2, 2, 3, 0, 0> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_pooler_m16 {
constexpr int BN = 16;
constexpr int CS = 9;
constexpr int KC = 2;
constexpr int CWG = 3;
constexpr int SP = 2;
constexpr int NACC = 2;
constexpr int LEAN = 3;
constexpr int PRE = 0;
constexpr int FMT = 0;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t bg_mapa(const void* local, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}
// 16 bytes into another CTA's shared memory, completing on that CTA's mbarrier by byte count (no fence needed).
__device__ __forceinline__ void bg_st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bg_wait_cluster(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
// ---- bulk-fed swapped WGMMA engine ("bk"): see tools/make_bk_variant.py.
__device__ __forceinline__ void bk_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// ---- compressed bulk-fed swapped WGMMA engine ("bkz"), register-A form: see tools/make_bkz_variant.py, tools/bkz.py.
__device__ __forceinline__ uint32_t bkz_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Four BF16 words from four sign/mantissa bytes s and four exponent bytes e: w = sign << 15 | e << 7 | mantissa.
__device__ __forceinline__ void bkz_words(uint32_t s, uint32_t e, uint32_t& w01, uint32_t& w23) {
    const uint32_t lo = bkz_bitsel(e << 7, s, 0x80808080u);  // low bytes: e & 1, mantissa
    const uint32_t hi = bkz_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, e >> 1
    w01 = __byte_perm(lo, hi, 0x5140);
    w23 = __byte_perm(lo, hi, 0x7362);
}
// BKZ2b (dev/patch_bkz2b.py): eight elements' A-fragment words from their low bytes (loA: elements 0-3, loB: 4-7),
// their nibble word nw (bits 0-2 gA, 3 sB, 4-6 gB, 7 sA per byte) and the rows' high-byte bases c4 (bytes C', C', C'', C'').
__device__ __forceinline__ void bkz2b_words(uint32_t loA, uint32_t loB, uint32_t nw, uint32_t c4, uint32_t* f) {
    const uint32_t hiA = c4 + (nw & 0x87878787u);
    const uint32_t hiB = c4 + ((nw >> 4) & 0x07070707u) + ((nw << 4) & 0x80808080u);
    f[0] = __byte_perm(loA, hiA, 0x5140);
    f[1] = __byte_perm(loA, hiA, 0x7362);
    f[2] = __byte_perm(loB, hiB, 0x5140);
    f[3] = __byte_perm(loB, hiB, 0x7362);
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %13, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
template <int R> __device__ __forceinline__ void fence_frag(uint32_t* a) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
// ---- lean bkz consumer helpers (dev/patch_bkz_percase.py): 32-bit shared addresses, pinned thread constants
__device__ __forceinline__ uint32_t bkl_pin(uint32_t v) {  // an opaque copy: ptxas keeps it, cannot recompute it
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u8(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint2 bkl_v2(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint4 bkl_v4(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void bkl_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bkl_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// ---- fused two-box decode (dev/patch_bkz_fuse2.py): both boxes' shared loads first, straight-line decode, then the
// rare raw-box / raw-row patches; same output as bkz_decode_frag_a on each box
__device__ __forceinline__ void bkz_words_box_a(uint32_t h0, uint32_t h1, uint4 s0, uint4 s1, uint4 n, uint32_t* f) {
    const uint32_t b4 = __byte_perm(h0, h1, 0x4400);
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const uint32_t nw[4] = {n.x, n.y, n.z, n.w};
    {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            bkz_words(sw[2 * q], b4 - (nw[q] & 0x0F0F0F0Fu), f[4 * q], f[4 * q + 1]);
            bkz_words(sw[2 * q + 1], b4 - ((nw[q] >> 4) & 0x0F0F0F0Fu), f[4 * q + 2], f[4 * q + 3]);
        }
    }
}
__device__ __forceinline__ void bkz_patch_a(uint32_t cbox, int size, uint32_t h0, uint32_t h1, uint32_t* f,
                                            uint32_t o_raw, uint32_t o_rawbox) {
    if (size == 8192) {  // raw box: the fragments verbatim
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 v = bkl_v4(cbox + o_rawbox + 16 * j);
            f[4 * j] = v.x; f[4 * j + 1] = v.y; f[4 * j + 2] = v.z; f[4 * j + 3] = v.w;
        }
        return;
    }
    if (h0 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h0 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q] = bkl_u32(rr + 32 * q); f[4 * q + 2] = bkl_u32(rr + 32 * q + 16); }
    }
    if (h1 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h1 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q + 1] = bkl_u32(rr + 32 * q); f[4 * q + 3] = bkl_u32(rr + 32 * q + 16); }
    }
}
__device__ __forceinline__ void bkz_decode2_a(uint32_t c0, int sz0, int sz1, uint32_t* f, uint32_t o_hdr, uint32_t o_s,
                                              uint32_t o_n, uint32_t o_raw, uint32_t o_rawbox) {
    const uint32_t c1 = c0 + (uint32_t)sz0;
    const uint32_t h00 = bkl_u8(c0 + o_hdr), h01 = bkl_u8(c0 + o_hdr + 8);
    const uint32_t h10 = bkl_u8(c1 + o_hdr), h11 = bkl_u8(c1 + o_hdr + 8);
    const uint4 s00 = bkl_v4(c0 + o_s), s01 = bkl_v4(c0 + o_s + 16), n0 = bkl_v4(c0 + o_n);
    const uint4 s10 = bkl_v4(c1 + o_s), s11 = bkl_v4(c1 + o_s + 16), n1 = bkl_v4(c1 + o_n);
    bkz_words_box_a(h00, h01, s00, s01, n0, f);
    bkz_words_box_a(h10, h11, s10, s11, n1, f + 16);
    if (sz0 != 6208) bkz_patch_a(c0, sz0, h00, h01, f, o_raw, o_rawbox);  // warpgroup-uniform branch (box sizes)
    if (sz1 != 6208) bkz_patch_a(c1, sz1, h10, h11, f + 16, o_raw, o_rawbox);
}
// the largest x ring (cs .. xs slots) that fits beside the weight ring and the rest of shared memory
__host__ __device__ constexpr int bkz_xs_fit(int cs, int fixed, int xb, int xs) {
    return fixed + xs * (xb + 8) <= 227 * 1024 || xs <= cs ? xs : bkz_xs_fit(cs, fixed, xb, xs - 1);
}
struct BkzShape {
    static constexpr int UNITS = 4;                           // 16-row x BN units (one per consumer warp), all owned by rank SP - 1
    static constexpr int UNIT_FLOATS = 16 * BN;
    static constexpr int RECV = SP > 1 ? (SP - 1) * UNITS * UNIT_FLOATS * 4 : 0;
    static constexpr int CB = KC * 8192;                      // compressed capacity per stage (a raw box is 8 KB)
    static constexpr int XB = KC * BN * 128;                  // x per stage
    static constexpr int CSLOT = CB;                          // weight slot: freed once decoded
    static constexpr int OP_ = 128 + 16;
    static constexpr int REST = ((BN * OP_ + 1023) / 1024) * 1024 + (CWG - 1) * 128 * (BN / 2) * 4 +
                                (SP > 1 ? (SP - 1) * 4 * 16 * BN * 4 : 0) + (2 * CS + 1) * 8 +
                                ((CS * KC * 4 + 7) / 8) * 8 + 520;  // the rest of smem_bytes at K = 8192
    static constexpr int XS = bkz_xs_fit(CS, CS * CB + REST, XB, CS + CWG);  // x slots: held until their WGMMAs retire
    static constexpr int CRING = CS * CSLOT + XS * XB;
    static constexpr int OP = 128 + 16;                       // staged BF16 token row pitch (64 columns + 16 bytes)
    static constexpr int OUT_STAGE = ((BN * OP + 1023) / 1024) * 1024;
    static constexpr int THREADS = 128 * CWG + 32;
    static constexpr int RED = (CWG - 1) * 128 * (BN / 2) * 4;  // the other warpgroups' FP32 partials
    static constexpr int SIZES = ((CS * KC * 4 + 7) / 8) * 8;  // int32 box sizes per slot (producer-written)
    static __host__ __device__ constexpr int smem_bytes(int K) {
        return CRING + OUT_STAGE + RED + RECV + (2 * CS + 1 + XS) * 8 + SIZES + ((K / 64 + 1) * 4 + 7) / 8 * 8;
    }
};
// Threads 0..128 CWG - 1: the consumer warpgroups (W rows 64 rt.., BN tokens; warpgroup g runs stages g, g + CWG, ...);
// the last warp: the producer (one thread issues).
struct BkzFirst { int32_t o0[160]; };
// per CTA (rt SP + ks): byte offset of its first box (prepare)
struct BkzPre { int32_t o[160 * 37]; };
__device__ __forceinline__ void bkz_expect_tx(uint64_t* bar, uint32_t bytes) {  // expect bytes, no arrive
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

// proj_bkz on stage-major boxes (prepare: bkz_stage_major): `off` holds per-CTA stage tables [CTA][stage][KC box
// starts, stage end] instead of the boxes' offsets; everything else as proj_bkz.
__global__ void __launch_bounds__(128 * CWG + 32, 1) kern(const uint8_t* __restrict__ wz, const int32_t* __restrict__ off,
                                                              const __grid_constant__ BkzFirst first,
                                                              const __grid_constant__ CUtensorMap tx,
                                                              __nv_bfloat16* __restrict__ out, int M, int Nout, int K) {
    using G = BkzShape;
    static_assert(CS % CWG == 0 && CS >= 2 * CWG, "a ring slot must always belong to one consumer warpgroup (phase order)");
    static_assert(CWG >= 1 && CWG <= 4 && (KC == 1 || KC == 2) && 4 * KC % NACC == 0, "bkz instance");
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* ostage = smem + G::CRING;
    float* red = (float*)(ostage + G::OUT_STAGE);
    float* recv = (float*)((uint8_t*)red + G::RED);
    uint64_t* cfull = (uint64_t*)((uint8_t*)recv + G::RECV);
    uint64_t* cempty = cfull + CS;
    uint64_t* rbar = cempty + CS;
    uint64_t* xempty = rbar + 1;                                // x slots: free once their WGMMAs retired
    int32_t* sizes = (int32_t*)(xempty + G::XS);
    int32_t* soff = (int32_t*)((uint8_t*)sizes + G::SIZES);  // this CTA's stage table (NS (KC + 1) entries)
    uint8_t* xring = smem + CS * G::CSLOT;                      // x tile of stage i: slot i % XS

    const int rt = blockIdx.x, ks = SP > 1 ? blockIdx.z : 0;  // ks == %cluster_ctarank: the cluster is (1, 1, SP)
    const int KT = K / 64, NSA = KT / KC;                       // stages over all of K
    const int st0 = SP > 1 ? ks * NSA / SP : 0;                 // this rank's first stage
    const int NS = SP > 1 ? (ks + 1) * NSA / SP - st0 : NSA;    // stages this CTA runs
    if (threadIdx.x == 128 * CWG) {  // the producer: barriers, then stage 0 before any dependent load
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < CS; s++) { mbar_init(cfull + s, 1); mbar_init(cempty + s, 4); }  // one arrive per warp
        for (int s = 0; s < G::XS; s++) mbar_init(xempty + s, 1);
        if (SP > 1) {  // the last rank's: completes once every byte the other ranks push into it has landed
            mbar_init(rbar, 1);
            mbar_expect_tx(rbar, (uint32_t)(ks == SP - 1 ? (SP - 1) * G::UNITS * G::UNIT_FLOATS * 4 : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // stage 0: KC raw-box sizes from the first box (an upper bound on its packed boxes; the buffer is padded);
        // its box sizes and the arrive follow once the offsets are in shared memory
        {
        bkz_expect_tx(cfull, KC * 8192 + G::XB);
        bk_bulk_g2s(smem, wz + first.o0[rt * SP + ks], KC * 8192, cfull);
#pragma unroll
        for (int j = 0; j < KC; j++) tma_2d(xring + j * BN * 128, &tx, (st0 * KC + j) * 64, 0, cfull);
        }
    }
    {   // the CTA's stage table, once, into shared memory: per stage its KC box starts and its end
        const int TBL = (NSA + SP - 1) / SP * (KC + 1);
        const int32_t* boff = off + (size_t)(rt * SP + ks) * TBL;
        for (int e = threadIdx.x; e < NS * (KC + 1); e += blockDim.x) soff[e] = boff[e];
    }
    __syncthreads();
    
    if (SP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if (threadIdx.x >= 128 * CWG) {
        if (threadIdx.x == 128 * CWG) {
            for (int i = PRE ? (NS < (CS < PRE ? CS : PRE) ? NS : (CS < PRE ? CS : PRE)) : 0; i < NS; i++) {
                const int s = i % CS;
                if (i >= CS) mbar_wait(cempty + s, ((i / CS) - 1) & 1);
                const int xs = i % G::XS;
                if (i >= G::XS) mbar_wait(xempty + xs, ((i / G::XS) - 1) & 1);
                uint8_t* cst = smem + s * G::CSLOT;
                const int kb = i;
                const int32_t o0 = soff[kb * (KC + 1)];
#pragma unroll
                for (int j = 0; j < KC; j++) sizes[s * KC + j] = soff[kb * (KC + 1) + j + 1] - soff[kb * (KC + 1) + j];
                const uint32_t bytes = (uint32_t)(soff[kb * (KC + 1) + KC] - o0);
                if (!PRE && i == 0) {  // issued at entry: its sizes are written, now the arrive
                    mbar_arrive(cfull);
                    continue;
                }
                mbar_expect_tx(cfull + s, bytes + G::XB);
                bk_bulk_g2s(cst, wz + o0, bytes, cfull + s);
#pragma unroll
                for (int j = 0; j < KC; j++) tma_2d(xring + xs * G::XB + j * BN * 128, &tx, ((st0 + i) * KC + j) * 64, 0, cfull + s);
            }
        }
        return;
    }
    const int g = threadIdx.x / 128, t = threadIdx.x % 128;
    float accs[NACC][BN / 2];
#pragma unroll
    for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < BN / 2; i++) accs[a][i] = 0.f;
    uint32_t frag[2][KC * 16];  // double-buffered A fragments: stage i decodes into frag[i % 2]
    {
        // lean stage loop (LEAN 1: per-warpgroup instances, LEAN 2: one copy): uniform slot / phase / x-slot counters
        // stepped by CWG (CS % CWG == 0), 32-bit shared addresses, pinned per-thread box offsets.
        const uint32_t a_ring = smem_u32(smem), a_cfull = smem_u32(cfull), a_cempty = smem_u32(cempty);
        const uint32_t a_xempty = smem_u32(xempty), a_sizes = smem_u32(sizes);
        const uint32_t dlo0 = (uint32_t)gmma_desc(xring);  // descriptor low word of x slot 0 (high word 0x40000040)
        const uint32_t o_hdr = bkl_pin((uint32_t)((t / 32) * 16 + (t % 32) / 4)), o_s = bkl_pin(64u + 32u * (uint32_t)t);
        const uint32_t o_n = bkl_pin(64u + 4096u + 16u * (uint32_t)t), o_raw = bkl_pin(6208u + 4u * (uint32_t)(t % 4));
        const uint32_t o_rawbox = bkl_pin(64u * (uint32_t)t);
        auto run = [&](const int GG) {
            int cs = GG, cph = 0, xsl = GG, xprev = 0;
            auto stage = [&](int i, uint32_t* f) {
                bkl_wait(a_cfull + 8u * (uint32_t)cs, (uint32_t)cph);
                const uint32_t cst = a_ring + (uint32_t)cs * (uint32_t)G::CSLOT;
                int sz[KC];
                {
                    const uint2 v = bkl_v2(a_sizes + 8u * (uint32_t)cs);
                    sz[0] = (int)v.x;
                    sz[1] = (int)v.y;
                }
                {  // both boxes' loads first (dev/patch_bkz_fuse2.py)
                    bkz_decode2_a(cst, sz[0], sz[1], f, o_hdr, o_s, o_n, o_raw, o_rawbox);
                }
                fence_frag<KC * 16>(f);
                // the weight slot is decoded into registers: free it now (one arrive per warp)
                __syncwarp();
                if (t % 32 == 0 && i + CS < NS) bkl_arrive(a_cempty + 8u * (uint32_t)cs);
                // The previous stage's WGMMAs (issued before this decode, far shorter than it) are done: free its x slot.
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                if (i >= CWG && t == 0 && i - CWG + G::XS < NS) bkl_arrive(a_xempty + 8u * (uint32_t)xprev);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                const uint32_t dlo = dlo0 + (((uint32_t)xsl * (uint32_t)G::XB) >> 4);
    #pragma unroll
                for (int j = 0; j < KC; j++) {
    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const uint64_t db = ((uint64_t)0x40000040u << 32) | (uint64_t)(dlo + (uint32_t)((j * BN * 128) >> 4) + 2u * k);
                        wgmma_rs(accs[(j * 4 + k) % NACC], f + 16 * j + 4 * k, db, 1);
                    }
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                xprev = xsl;
                cs += CWG;
                if (cs >= CS) { cs -= CS; cph ^= 1; }
                xsl += CWG;
                if (xsl >= G::XS) xsl -= G::XS;
            };
            int i = GG;
            for (; i + CWG < NS; i += 2 * CWG) {
                stage(i, frag[0]);
                fence_frag<KC * 16>(frag[1]);
                stage(i + CWG, frag[1]);
                fence_frag<KC * 16>(frag[0]);
            }
            if (i < NS) stage(i, frag[0]);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        };
        {  // warp-uniform by broadcast (CUTLASS's canonical_warp_group_idx idiom)
            run(__shfl_sync(0xFFFFFFFFu, g, 0));
        }
    }
    fence_frag<KC * 16>(frag[0]);
    fence_frag<KC * 16>(frag[1]);
#pragma unroll
    for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
    float* acc = accs[0];
#pragma unroll
    for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int q = 0; q < BN / 2; q++) acc[q] += accs[a][q];
    if (CWG > 1) {  // the other warpgroups' partials into warpgroup 0 ([warpgroup - 1][q][thread]: conflict-free)
        if (g > 0) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) red[((g - 1) * (BN / 2) + q) * 128 + t] = acc[q];
        }
        asm volatile("bar.sync 2, %0;" :: "r"(128 * CWG) : "memory");
        if (g > 0) return;
        for (int p = 0; p < CWG - 1; p++) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) acc[q] += red[(p * (BN / 2) + q) * 128 + t];
        }
    }
    const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
    const int unit = w;
    if (SP > 1) {
        // Split-K through DSMEM: every rank but the last pushes its FP32 accumulators into the last rank's receive
        // buffer (st.async, completing on its rbar by byte count) and is done; the last rank (the most stages when
        // the split is uneven) adds them and stores every column, so no exchange follows its own loop.
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        constexpr int q = SP - 1;
        if (ks != q) {
            const int slot = ks * G::UNITS + unit;
            const uint32_t rdst = bg_mapa(recv + slot * G::UNIT_FLOATS + l * 4, q), rb = bg_mapa(rbar, q);
#pragma unroll
            for (int j4 = 0; j4 < BN / 8; j4++)
                bg_st_async4(rdst + j4 * 512, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            return;
        }
        bg_wait_cluster(rbar, 0);
        {
            for (int p = 0; p < SP - 1; p++) {
                const float* src = recv + (p * G::UNITS + unit) * G::UNIT_FLOATS + l * 4;
#pragma unroll
                for (int j4 = 0; j4 < BN / 8; j4++) {
                    const float4 v = *(const float4*)(src + j4 * 128);
                    acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
                }
            }
        }
    }
    // acc[4j + q] (warp w, lane l): W row 16 w + l / 4 (+8 for q >= 2) = output column, token 8 j + 2 (l % 4) + (q & 1).
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            *(__nv_bfloat16*)(ostage + (8 * j + 2 * (l % 4) + (q & 1)) * G::OP + (16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                __float2bfloat16(acc[4 * j + q]);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int col0 = rt * 64;
#pragma unroll 4
    for (int e = threadIdx.x; e < BN * 8; e += 128) {
        const int tok = e / 8, ch = e % 8;
        if (tok < M)
            *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(ostage + tok * G::OP + ch * 16);
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}
// proj_bkz_sm's stage table is longer than proj_bkz's offsets: (K / 64 / KC) (KC + 1) + 1 entries instead of K / 64 + 1
static int bkz_sm_extra(int K, int KC) { return ((K / 64 / KC * (KC + 1) + 1) * 4 + 7) / 8 * 8 - ((K / 64 + 1) * 4 + 7) / 8 * 8; }

// host launcher (from BKZ_SM_LAUNCHF: grid (N / 64, 1, SP), cluster (1, 1, SP), the CTAs' first-box offsets as a
// kernel parameter)
void run(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 4096, K = 8192;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 16 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                off.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == Nout, "pooler_m16: operands");
    TORCH_CHECK(first.numel() == (Nout / 64) * SP && first.device().is_cpu() && first.scalar_type() == at::kInt,
                "pooler_m16: first offsets");
    const int smem = BkzShape::smem_bytes(K) + bkz_sm_extra(K, KC);
    static bool attr_ = false;
    if (!attr_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    BkzFirst p = {};
    for (int i = 0; i < (Nout / 64) * SP; i++) p.o0[i] = first.data_ptr<int32_t>()[i];
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, BN);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Nout / 64, 1, SP);
    cfg.blockDim = dim3(BkzShape::THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = SP;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (const int32_t*)off.data_ptr(), p, tx,
                                      (__nv_bfloat16*)out.data_ptr(), M, Nout, K));
}

}  // namespace c_pooler_m16

// ===== case pooler_m32: proj_bkz_sm<32, 8, 2, 2, 2, 2, 3, 0, 0> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_pooler_m32 {
constexpr int BN = 32;
constexpr int CS = 8;
constexpr int KC = 2;
constexpr int CWG = 2;
constexpr int SP = 2;
constexpr int NACC = 2;
constexpr int LEAN = 3;
constexpr int PRE = 0;
constexpr int FMT = 0;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t bg_mapa(const void* local, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}
// 16 bytes into another CTA's shared memory, completing on that CTA's mbarrier by byte count (no fence needed).
__device__ __forceinline__ void bg_st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bg_wait_cluster(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
// ---- bulk-fed swapped WGMMA engine ("bk"): see tools/make_bk_variant.py.
__device__ __forceinline__ void bk_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// ---- compressed bulk-fed swapped WGMMA engine ("bkz"), register-A form: see tools/make_bkz_variant.py, tools/bkz.py.
__device__ __forceinline__ uint32_t bkz_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Four BF16 words from four sign/mantissa bytes s and four exponent bytes e: w = sign << 15 | e << 7 | mantissa.
__device__ __forceinline__ void bkz_words(uint32_t s, uint32_t e, uint32_t& w01, uint32_t& w23) {
    const uint32_t lo = bkz_bitsel(e << 7, s, 0x80808080u);  // low bytes: e & 1, mantissa
    const uint32_t hi = bkz_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, e >> 1
    w01 = __byte_perm(lo, hi, 0x5140);
    w23 = __byte_perm(lo, hi, 0x7362);
}
// BKZ2b (dev/patch_bkz2b.py): eight elements' A-fragment words from their low bytes (loA: elements 0-3, loB: 4-7),
// their nibble word nw (bits 0-2 gA, 3 sB, 4-6 gB, 7 sA per byte) and the rows' high-byte bases c4 (bytes C', C', C'', C'').
__device__ __forceinline__ void bkz2b_words(uint32_t loA, uint32_t loB, uint32_t nw, uint32_t c4, uint32_t* f) {
    const uint32_t hiA = c4 + (nw & 0x87878787u);
    const uint32_t hiB = c4 + ((nw >> 4) & 0x07070707u) + ((nw << 4) & 0x80808080u);
    f[0] = __byte_perm(loA, hiA, 0x5140);
    f[1] = __byte_perm(loA, hiA, 0x7362);
    f[2] = __byte_perm(loB, hiB, 0x5140);
    f[3] = __byte_perm(loB, hiB, 0x7362);
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
template <int R> __device__ __forceinline__ void fence_frag(uint32_t* a) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
// ---- lean bkz consumer helpers (dev/patch_bkz_percase.py): 32-bit shared addresses, pinned thread constants
__device__ __forceinline__ uint32_t bkl_pin(uint32_t v) {  // an opaque copy: ptxas keeps it, cannot recompute it
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u8(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint2 bkl_v2(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint4 bkl_v4(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void bkl_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bkl_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// ---- fused two-box decode (dev/patch_bkz_fuse2.py): both boxes' shared loads first, straight-line decode, then the
// rare raw-box / raw-row patches; same output as bkz_decode_frag_a on each box
__device__ __forceinline__ void bkz_words_box_a(uint32_t h0, uint32_t h1, uint4 s0, uint4 s1, uint4 n, uint32_t* f) {
    const uint32_t b4 = __byte_perm(h0, h1, 0x4400);
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const uint32_t nw[4] = {n.x, n.y, n.z, n.w};
    {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            bkz_words(sw[2 * q], b4 - (nw[q] & 0x0F0F0F0Fu), f[4 * q], f[4 * q + 1]);
            bkz_words(sw[2 * q + 1], b4 - ((nw[q] >> 4) & 0x0F0F0F0Fu), f[4 * q + 2], f[4 * q + 3]);
        }
    }
}
__device__ __forceinline__ void bkz_patch_a(uint32_t cbox, int size, uint32_t h0, uint32_t h1, uint32_t* f,
                                            uint32_t o_raw, uint32_t o_rawbox) {
    if (size == 8192) {  // raw box: the fragments verbatim
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 v = bkl_v4(cbox + o_rawbox + 16 * j);
            f[4 * j] = v.x; f[4 * j + 1] = v.y; f[4 * j + 2] = v.z; f[4 * j + 3] = v.w;
        }
        return;
    }
    if (h0 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h0 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q] = bkl_u32(rr + 32 * q); f[4 * q + 2] = bkl_u32(rr + 32 * q + 16); }
    }
    if (h1 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h1 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q + 1] = bkl_u32(rr + 32 * q); f[4 * q + 3] = bkl_u32(rr + 32 * q + 16); }
    }
}
__device__ __forceinline__ void bkz_decode2_a(uint32_t c0, int sz0, int sz1, uint32_t* f, uint32_t o_hdr, uint32_t o_s,
                                              uint32_t o_n, uint32_t o_raw, uint32_t o_rawbox) {
    const uint32_t c1 = c0 + (uint32_t)sz0;
    const uint32_t h00 = bkl_u8(c0 + o_hdr), h01 = bkl_u8(c0 + o_hdr + 8);
    const uint32_t h10 = bkl_u8(c1 + o_hdr), h11 = bkl_u8(c1 + o_hdr + 8);
    const uint4 s00 = bkl_v4(c0 + o_s), s01 = bkl_v4(c0 + o_s + 16), n0 = bkl_v4(c0 + o_n);
    const uint4 s10 = bkl_v4(c1 + o_s), s11 = bkl_v4(c1 + o_s + 16), n1 = bkl_v4(c1 + o_n);
    bkz_words_box_a(h00, h01, s00, s01, n0, f);
    bkz_words_box_a(h10, h11, s10, s11, n1, f + 16);
    if (sz0 != 6208) bkz_patch_a(c0, sz0, h00, h01, f, o_raw, o_rawbox);  // warpgroup-uniform branch (box sizes)
    if (sz1 != 6208) bkz_patch_a(c1, sz1, h10, h11, f + 16, o_raw, o_rawbox);
}
// the largest x ring (cs .. xs slots) that fits beside the weight ring and the rest of shared memory
__host__ __device__ constexpr int bkz_xs_fit(int cs, int fixed, int xb, int xs) {
    return fixed + xs * (xb + 8) <= 227 * 1024 || xs <= cs ? xs : bkz_xs_fit(cs, fixed, xb, xs - 1);
}
struct BkzShape {
    static constexpr int UNITS = 4;                           // 16-row x BN units (one per consumer warp), all owned by rank SP - 1
    static constexpr int UNIT_FLOATS = 16 * BN;
    static constexpr int RECV = SP > 1 ? (SP - 1) * UNITS * UNIT_FLOATS * 4 : 0;
    static constexpr int CB = KC * 8192;                      // compressed capacity per stage (a raw box is 8 KB)
    static constexpr int XB = KC * BN * 128;                  // x per stage
    static constexpr int CSLOT = CB;                          // weight slot: freed once decoded
    static constexpr int OP_ = 128 + 16;
    static constexpr int REST = ((BN * OP_ + 1023) / 1024) * 1024 + (CWG - 1) * 128 * (BN / 2) * 4 +
                                (SP > 1 ? (SP - 1) * 4 * 16 * BN * 4 : 0) + (2 * CS + 1) * 8 +
                                ((CS * KC * 4 + 7) / 8) * 8 + 520;  // the rest of smem_bytes at K = 8192
    static constexpr int XS = bkz_xs_fit(CS, CS * CB + REST, XB, CS + CWG);  // x slots: held until their WGMMAs retire
    static constexpr int CRING = CS * CSLOT + XS * XB;
    static constexpr int OP = 128 + 16;                       // staged BF16 token row pitch (64 columns + 16 bytes)
    static constexpr int OUT_STAGE = ((BN * OP + 1023) / 1024) * 1024;
    static constexpr int THREADS = 128 * CWG + 32;
    static constexpr int RED = (CWG - 1) * 128 * (BN / 2) * 4;  // the other warpgroups' FP32 partials
    static constexpr int SIZES = ((CS * KC * 4 + 7) / 8) * 8;  // int32 box sizes per slot (producer-written)
    static __host__ __device__ constexpr int smem_bytes(int K) {
        return CRING + OUT_STAGE + RED + RECV + (2 * CS + 1 + XS) * 8 + SIZES + ((K / 64 + 1) * 4 + 7) / 8 * 8;
    }
};
// Threads 0..128 CWG - 1: the consumer warpgroups (W rows 64 rt.., BN tokens; warpgroup g runs stages g, g + CWG, ...);
// the last warp: the producer (one thread issues).
struct BkzFirst { int32_t o0[160]; };
// per CTA (rt SP + ks): byte offset of its first box (prepare)
struct BkzPre { int32_t o[160 * 37]; };
__device__ __forceinline__ void bkz_expect_tx(uint64_t* bar, uint32_t bytes) {  // expect bytes, no arrive
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

// proj_bkz on stage-major boxes (prepare: bkz_stage_major): `off` holds per-CTA stage tables [CTA][stage][KC box
// starts, stage end] instead of the boxes' offsets; everything else as proj_bkz.
__global__ void __launch_bounds__(128 * CWG + 32, 1) kern(const uint8_t* __restrict__ wz, const int32_t* __restrict__ off,
                                                              const __grid_constant__ BkzFirst first,
                                                              const __grid_constant__ CUtensorMap tx,
                                                              __nv_bfloat16* __restrict__ out, int M, int Nout, int K) {
    using G = BkzShape;
    static_assert(CS % CWG == 0 && CS >= 2 * CWG, "a ring slot must always belong to one consumer warpgroup (phase order)");
    static_assert(CWG >= 1 && CWG <= 4 && (KC == 1 || KC == 2) && 4 * KC % NACC == 0, "bkz instance");
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* ostage = smem + G::CRING;
    float* red = (float*)(ostage + G::OUT_STAGE);
    float* recv = (float*)((uint8_t*)red + G::RED);
    uint64_t* cfull = (uint64_t*)((uint8_t*)recv + G::RECV);
    uint64_t* cempty = cfull + CS;
    uint64_t* rbar = cempty + CS;
    uint64_t* xempty = rbar + 1;                                // x slots: free once their WGMMAs retired
    int32_t* sizes = (int32_t*)(xempty + G::XS);
    int32_t* soff = (int32_t*)((uint8_t*)sizes + G::SIZES);  // this CTA's stage table (NS (KC + 1) entries)
    uint8_t* xring = smem + CS * G::CSLOT;                      // x tile of stage i: slot i % XS

    const int rt = blockIdx.x, ks = SP > 1 ? blockIdx.z : 0;  // ks == %cluster_ctarank: the cluster is (1, 1, SP)
    const int KT = K / 64, NSA = KT / KC;                       // stages over all of K
    const int st0 = SP > 1 ? ks * NSA / SP : 0;                 // this rank's first stage
    const int NS = SP > 1 ? (ks + 1) * NSA / SP - st0 : NSA;    // stages this CTA runs
    if (threadIdx.x == 128 * CWG) {  // the producer: barriers, then stage 0 before any dependent load
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < CS; s++) { mbar_init(cfull + s, 1); mbar_init(cempty + s, 4); }  // one arrive per warp
        for (int s = 0; s < G::XS; s++) mbar_init(xempty + s, 1);
        if (SP > 1) {  // the last rank's: completes once every byte the other ranks push into it has landed
            mbar_init(rbar, 1);
            mbar_expect_tx(rbar, (uint32_t)(ks == SP - 1 ? (SP - 1) * G::UNITS * G::UNIT_FLOATS * 4 : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // stage 0: KC raw-box sizes from the first box (an upper bound on its packed boxes; the buffer is padded);
        // its box sizes and the arrive follow once the offsets are in shared memory
        {
        bkz_expect_tx(cfull, KC * 8192 + G::XB);
        bk_bulk_g2s(smem, wz + first.o0[rt * SP + ks], KC * 8192, cfull);
#pragma unroll
        for (int j = 0; j < KC; j++) tma_2d(xring + j * BN * 128, &tx, (st0 * KC + j) * 64, 0, cfull);
        }
    }
    {   // the CTA's stage table, once, into shared memory: per stage its KC box starts and its end
        const int TBL = (NSA + SP - 1) / SP * (KC + 1);
        const int32_t* boff = off + (size_t)(rt * SP + ks) * TBL;
        for (int e = threadIdx.x; e < NS * (KC + 1); e += blockDim.x) soff[e] = boff[e];
    }
    __syncthreads();
    
    if (SP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if (threadIdx.x >= 128 * CWG) {
        if (threadIdx.x == 128 * CWG) {
            for (int i = PRE ? (NS < (CS < PRE ? CS : PRE) ? NS : (CS < PRE ? CS : PRE)) : 0; i < NS; i++) {
                const int s = i % CS;
                if (i >= CS) mbar_wait(cempty + s, ((i / CS) - 1) & 1);
                const int xs = i % G::XS;
                if (i >= G::XS) mbar_wait(xempty + xs, ((i / G::XS) - 1) & 1);
                uint8_t* cst = smem + s * G::CSLOT;
                const int kb = i;
                const int32_t o0 = soff[kb * (KC + 1)];
#pragma unroll
                for (int j = 0; j < KC; j++) sizes[s * KC + j] = soff[kb * (KC + 1) + j + 1] - soff[kb * (KC + 1) + j];
                const uint32_t bytes = (uint32_t)(soff[kb * (KC + 1) + KC] - o0);
                if (!PRE && i == 0) {  // issued at entry: its sizes are written, now the arrive
                    mbar_arrive(cfull);
                    continue;
                }
                mbar_expect_tx(cfull + s, bytes + G::XB);
                bk_bulk_g2s(cst, wz + o0, bytes, cfull + s);
#pragma unroll
                for (int j = 0; j < KC; j++) tma_2d(xring + xs * G::XB + j * BN * 128, &tx, ((st0 + i) * KC + j) * 64, 0, cfull + s);
            }
        }
        return;
    }
    const int g = threadIdx.x / 128, t = threadIdx.x % 128;
    float accs[NACC][BN / 2];
#pragma unroll
    for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < BN / 2; i++) accs[a][i] = 0.f;
    uint32_t frag[2][KC * 16];  // double-buffered A fragments: stage i decodes into frag[i % 2]
    {
        // lean stage loop (LEAN 1: per-warpgroup instances, LEAN 2: one copy): uniform slot / phase / x-slot counters
        // stepped by CWG (CS % CWG == 0), 32-bit shared addresses, pinned per-thread box offsets.
        const uint32_t a_ring = smem_u32(smem), a_cfull = smem_u32(cfull), a_cempty = smem_u32(cempty);
        const uint32_t a_xempty = smem_u32(xempty), a_sizes = smem_u32(sizes);
        const uint32_t dlo0 = (uint32_t)gmma_desc(xring);  // descriptor low word of x slot 0 (high word 0x40000040)
        const uint32_t o_hdr = bkl_pin((uint32_t)((t / 32) * 16 + (t % 32) / 4)), o_s = bkl_pin(64u + 32u * (uint32_t)t);
        const uint32_t o_n = bkl_pin(64u + 4096u + 16u * (uint32_t)t), o_raw = bkl_pin(6208u + 4u * (uint32_t)(t % 4));
        const uint32_t o_rawbox = bkl_pin(64u * (uint32_t)t);
        auto run = [&](const int GG) {
            int cs = GG, cph = 0, xsl = GG, xprev = 0;
            auto stage = [&](int i, uint32_t* f) {
                bkl_wait(a_cfull + 8u * (uint32_t)cs, (uint32_t)cph);
                const uint32_t cst = a_ring + (uint32_t)cs * (uint32_t)G::CSLOT;
                int sz[KC];
                {
                    const uint2 v = bkl_v2(a_sizes + 8u * (uint32_t)cs);
                    sz[0] = (int)v.x;
                    sz[1] = (int)v.y;
                }
                {  // both boxes' loads first (dev/patch_bkz_fuse2.py)
                    bkz_decode2_a(cst, sz[0], sz[1], f, o_hdr, o_s, o_n, o_raw, o_rawbox);
                }
                fence_frag<KC * 16>(f);
                // the weight slot is decoded into registers: free it now (one arrive per warp)
                __syncwarp();
                if (t % 32 == 0 && i + CS < NS) bkl_arrive(a_cempty + 8u * (uint32_t)cs);
                // The previous stage's WGMMAs (issued before this decode, far shorter than it) are done: free its x slot.
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                if (i >= CWG && t == 0 && i - CWG + G::XS < NS) bkl_arrive(a_xempty + 8u * (uint32_t)xprev);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                const uint32_t dlo = dlo0 + (((uint32_t)xsl * (uint32_t)G::XB) >> 4);
    #pragma unroll
                for (int j = 0; j < KC; j++) {
    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const uint64_t db = ((uint64_t)0x40000040u << 32) | (uint64_t)(dlo + (uint32_t)((j * BN * 128) >> 4) + 2u * k);
                        wgmma_rs(accs[(j * 4 + k) % NACC], f + 16 * j + 4 * k, db, 1);
                    }
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                xprev = xsl;
                cs += CWG;
                if (cs >= CS) { cs -= CS; cph ^= 1; }
                xsl += CWG;
                if (xsl >= G::XS) xsl -= G::XS;
            };
            int i = GG;
            for (; i + CWG < NS; i += 2 * CWG) {
                stage(i, frag[0]);
                fence_frag<KC * 16>(frag[1]);
                stage(i + CWG, frag[1]);
                fence_frag<KC * 16>(frag[0]);
            }
            if (i < NS) stage(i, frag[0]);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        };
        {  // warp-uniform by broadcast (CUTLASS's canonical_warp_group_idx idiom)
            run(__shfl_sync(0xFFFFFFFFu, g, 0));
        }
    }
    fence_frag<KC * 16>(frag[0]);
    fence_frag<KC * 16>(frag[1]);
#pragma unroll
    for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
    float* acc = accs[0];
#pragma unroll
    for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int q = 0; q < BN / 2; q++) acc[q] += accs[a][q];
    if (CWG > 1) {  // the other warpgroups' partials into warpgroup 0 ([warpgroup - 1][q][thread]: conflict-free)
        if (g > 0) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) red[((g - 1) * (BN / 2) + q) * 128 + t] = acc[q];
        }
        asm volatile("bar.sync 2, %0;" :: "r"(128 * CWG) : "memory");
        if (g > 0) return;
        for (int p = 0; p < CWG - 1; p++) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) acc[q] += red[(p * (BN / 2) + q) * 128 + t];
        }
    }
    const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
    const int unit = w;
    if (SP > 1) {
        // Split-K through DSMEM: every rank but the last pushes its FP32 accumulators into the last rank's receive
        // buffer (st.async, completing on its rbar by byte count) and is done; the last rank (the most stages when
        // the split is uneven) adds them and stores every column, so no exchange follows its own loop.
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        constexpr int q = SP - 1;
        if (ks != q) {
            const int slot = ks * G::UNITS + unit;
            const uint32_t rdst = bg_mapa(recv + slot * G::UNIT_FLOATS + l * 4, q), rb = bg_mapa(rbar, q);
#pragma unroll
            for (int j4 = 0; j4 < BN / 8; j4++)
                bg_st_async4(rdst + j4 * 512, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            return;
        }
        bg_wait_cluster(rbar, 0);
        {
            for (int p = 0; p < SP - 1; p++) {
                const float* src = recv + (p * G::UNITS + unit) * G::UNIT_FLOATS + l * 4;
#pragma unroll
                for (int j4 = 0; j4 < BN / 8; j4++) {
                    const float4 v = *(const float4*)(src + j4 * 128);
                    acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
                }
            }
        }
    }
    // acc[4j + q] (warp w, lane l): W row 16 w + l / 4 (+8 for q >= 2) = output column, token 8 j + 2 (l % 4) + (q & 1).
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            *(__nv_bfloat16*)(ostage + (8 * j + 2 * (l % 4) + (q & 1)) * G::OP + (16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                __float2bfloat16(acc[4 * j + q]);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int col0 = rt * 64;
#pragma unroll 4
    for (int e = threadIdx.x; e < BN * 8; e += 128) {
        const int tok = e / 8, ch = e % 8;
        if (tok < M)
            *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(ostage + tok * G::OP + ch * 16);
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}
// proj_bkz_sm's stage table is longer than proj_bkz's offsets: (K / 64 / KC) (KC + 1) + 1 entries instead of K / 64 + 1
static int bkz_sm_extra(int K, int KC) { return ((K / 64 / KC * (KC + 1) + 1) * 4 + 7) / 8 * 8 - ((K / 64 + 1) * 4 + 7) / 8 * 8; }

// host launcher (from BKZ_SM_LAUNCHF: grid (N / 64, 1, SP), cluster (1, 1, SP), the CTAs' first-box offsets as a
// kernel parameter)
void run(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 4096, K = 8192;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 32 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                off.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == Nout, "pooler_m32: operands");
    TORCH_CHECK(first.numel() == (Nout / 64) * SP && first.device().is_cpu() && first.scalar_type() == at::kInt,
                "pooler_m32: first offsets");
    const int smem = BkzShape::smem_bytes(K) + bkz_sm_extra(K, KC);
    static bool attr_ = false;
    if (!attr_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    BkzFirst p = {};
    for (int i = 0; i < (Nout / 64) * SP; i++) p.o0[i] = first.data_ptr<int32_t>()[i];
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, BN);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Nout / 64, 1, SP);
    cfg.blockDim = dim3(BkzShape::THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = SP;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (const int32_t*)off.data_ptr(), p, tx,
                                      (__nv_bfloat16*)out.data_ptr(), M, Nout, K));
}

}  // namespace c_pooler_m32

// ===== case unpooler_m16: proj_bkz_sm<16, 9, 2, 3, 1, 1, 3, 0, 0> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_unpooler_m16 {
constexpr int BN = 16;
constexpr int CS = 9;
constexpr int KC = 2;
constexpr int CWG = 3;
constexpr int SP = 1;
constexpr int NACC = 1;
constexpr int LEAN = 3;
constexpr int PRE = 0;
constexpr int FMT = 0;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t bg_mapa(const void* local, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}
// 16 bytes into another CTA's shared memory, completing on that CTA's mbarrier by byte count (no fence needed).
__device__ __forceinline__ void bg_st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bg_wait_cluster(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
// ---- bulk-fed swapped WGMMA engine ("bk"): see tools/make_bk_variant.py.
__device__ __forceinline__ void bk_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// ---- compressed bulk-fed swapped WGMMA engine ("bkz"), register-A form: see tools/make_bkz_variant.py, tools/bkz.py.
__device__ __forceinline__ uint32_t bkz_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Four BF16 words from four sign/mantissa bytes s and four exponent bytes e: w = sign << 15 | e << 7 | mantissa.
__device__ __forceinline__ void bkz_words(uint32_t s, uint32_t e, uint32_t& w01, uint32_t& w23) {
    const uint32_t lo = bkz_bitsel(e << 7, s, 0x80808080u);  // low bytes: e & 1, mantissa
    const uint32_t hi = bkz_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, e >> 1
    w01 = __byte_perm(lo, hi, 0x5140);
    w23 = __byte_perm(lo, hi, 0x7362);
}
// BKZ2b (dev/patch_bkz2b.py): eight elements' A-fragment words from their low bytes (loA: elements 0-3, loB: 4-7),
// their nibble word nw (bits 0-2 gA, 3 sB, 4-6 gB, 7 sA per byte) and the rows' high-byte bases c4 (bytes C', C', C'', C'').
__device__ __forceinline__ void bkz2b_words(uint32_t loA, uint32_t loB, uint32_t nw, uint32_t c4, uint32_t* f) {
    const uint32_t hiA = c4 + (nw & 0x87878787u);
    const uint32_t hiB = c4 + ((nw >> 4) & 0x07070707u) + ((nw << 4) & 0x80808080u);
    f[0] = __byte_perm(loA, hiA, 0x5140);
    f[1] = __byte_perm(loA, hiA, 0x7362);
    f[2] = __byte_perm(loB, hiB, 0x5140);
    f[3] = __byte_perm(loB, hiB, 0x7362);
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %13, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
template <int R> __device__ __forceinline__ void fence_frag(uint32_t* a) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
// ---- lean bkz consumer helpers (dev/patch_bkz_percase.py): 32-bit shared addresses, pinned thread constants
__device__ __forceinline__ uint32_t bkl_pin(uint32_t v) {  // an opaque copy: ptxas keeps it, cannot recompute it
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u8(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint2 bkl_v2(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint4 bkl_v4(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void bkl_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bkl_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// ---- fused two-box decode (dev/patch_bkz_fuse2.py): both boxes' shared loads first, straight-line decode, then the
// rare raw-box / raw-row patches; same output as bkz_decode_frag_a on each box
__device__ __forceinline__ void bkz_words_box_a(uint32_t h0, uint32_t h1, uint4 s0, uint4 s1, uint4 n, uint32_t* f) {
    const uint32_t b4 = __byte_perm(h0, h1, 0x4400);
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const uint32_t nw[4] = {n.x, n.y, n.z, n.w};
    {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            bkz_words(sw[2 * q], b4 - (nw[q] & 0x0F0F0F0Fu), f[4 * q], f[4 * q + 1]);
            bkz_words(sw[2 * q + 1], b4 - ((nw[q] >> 4) & 0x0F0F0F0Fu), f[4 * q + 2], f[4 * q + 3]);
        }
    }
}
__device__ __forceinline__ void bkz_patch_a(uint32_t cbox, int size, uint32_t h0, uint32_t h1, uint32_t* f,
                                            uint32_t o_raw, uint32_t o_rawbox) {
    if (size == 8192) {  // raw box: the fragments verbatim
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 v = bkl_v4(cbox + o_rawbox + 16 * j);
            f[4 * j] = v.x; f[4 * j + 1] = v.y; f[4 * j + 2] = v.z; f[4 * j + 3] = v.w;
        }
        return;
    }
    if (h0 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h0 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q] = bkl_u32(rr + 32 * q); f[4 * q + 2] = bkl_u32(rr + 32 * q + 16); }
    }
    if (h1 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h1 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q + 1] = bkl_u32(rr + 32 * q); f[4 * q + 3] = bkl_u32(rr + 32 * q + 16); }
    }
}
__device__ __forceinline__ void bkz_decode2_a(uint32_t c0, int sz0, int sz1, uint32_t* f, uint32_t o_hdr, uint32_t o_s,
                                              uint32_t o_n, uint32_t o_raw, uint32_t o_rawbox) {
    const uint32_t c1 = c0 + (uint32_t)sz0;
    const uint32_t h00 = bkl_u8(c0 + o_hdr), h01 = bkl_u8(c0 + o_hdr + 8);
    const uint32_t h10 = bkl_u8(c1 + o_hdr), h11 = bkl_u8(c1 + o_hdr + 8);
    const uint4 s00 = bkl_v4(c0 + o_s), s01 = bkl_v4(c0 + o_s + 16), n0 = bkl_v4(c0 + o_n);
    const uint4 s10 = bkl_v4(c1 + o_s), s11 = bkl_v4(c1 + o_s + 16), n1 = bkl_v4(c1 + o_n);
    bkz_words_box_a(h00, h01, s00, s01, n0, f);
    bkz_words_box_a(h10, h11, s10, s11, n1, f + 16);
    if (sz0 != 6208) bkz_patch_a(c0, sz0, h00, h01, f, o_raw, o_rawbox);  // warpgroup-uniform branch (box sizes)
    if (sz1 != 6208) bkz_patch_a(c1, sz1, h10, h11, f + 16, o_raw, o_rawbox);
}
// the largest x ring (cs .. xs slots) that fits beside the weight ring and the rest of shared memory
__host__ __device__ constexpr int bkz_xs_fit(int cs, int fixed, int xb, int xs) {
    return fixed + xs * (xb + 8) <= 227 * 1024 || xs <= cs ? xs : bkz_xs_fit(cs, fixed, xb, xs - 1);
}
struct BkzShape {
    static constexpr int UNITS = 4;                           // 16-row x BN units (one per consumer warp), all owned by rank SP - 1
    static constexpr int UNIT_FLOATS = 16 * BN;
    static constexpr int RECV = SP > 1 ? (SP - 1) * UNITS * UNIT_FLOATS * 4 : 0;
    static constexpr int CB = KC * 8192;                      // compressed capacity per stage (a raw box is 8 KB)
    static constexpr int XB = KC * BN * 128;                  // x per stage
    static constexpr int CSLOT = CB;                          // weight slot: freed once decoded
    static constexpr int OP_ = 128 + 16;
    static constexpr int REST = ((BN * OP_ + 1023) / 1024) * 1024 + (CWG - 1) * 128 * (BN / 2) * 4 +
                                (SP > 1 ? (SP - 1) * 4 * 16 * BN * 4 : 0) + (2 * CS + 1) * 8 +
                                ((CS * KC * 4 + 7) / 8) * 8 + 520;  // the rest of smem_bytes at K = 8192
    static constexpr int XS = bkz_xs_fit(CS, CS * CB + REST, XB, CS + CWG);  // x slots: held until their WGMMAs retire
    static constexpr int CRING = CS * CSLOT + XS * XB;
    static constexpr int OP = 128 + 16;                       // staged BF16 token row pitch (64 columns + 16 bytes)
    static constexpr int OUT_STAGE = ((BN * OP + 1023) / 1024) * 1024;
    static constexpr int THREADS = 128 * CWG + 32;
    static constexpr int RED = (CWG - 1) * 128 * (BN / 2) * 4;  // the other warpgroups' FP32 partials
    static constexpr int SIZES = ((CS * KC * 4 + 7) / 8) * 8;  // int32 box sizes per slot (producer-written)
    static __host__ __device__ constexpr int smem_bytes(int K) {
        return CRING + OUT_STAGE + RED + RECV + (2 * CS + 1 + XS) * 8 + SIZES + ((K / 64 + 1) * 4 + 7) / 8 * 8;
    }
};
// Threads 0..128 CWG - 1: the consumer warpgroups (W rows 64 rt.., BN tokens; warpgroup g runs stages g, g + CWG, ...);
// the last warp: the producer (one thread issues).
struct BkzFirst { int32_t o0[160]; };
// per CTA (rt SP + ks): byte offset of its first box (prepare)
struct BkzPre { int32_t o[160 * 37]; };
__device__ __forceinline__ void bkz_expect_tx(uint64_t* bar, uint32_t bytes) {  // expect bytes, no arrive
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

// proj_bkz on stage-major boxes (prepare: bkz_stage_major): `off` holds per-CTA stage tables [CTA][stage][KC box
// starts, stage end] instead of the boxes' offsets; everything else as proj_bkz.
__global__ void __launch_bounds__(128 * CWG + 32, 1) kern(const uint8_t* __restrict__ wz, const int32_t* __restrict__ off,
                                                              const __grid_constant__ BkzFirst first,
                                                              const __grid_constant__ CUtensorMap tx,
                                                              __nv_bfloat16* __restrict__ out, int M, int Nout, int K) {
    using G = BkzShape;
    static_assert(CS % CWG == 0 && CS >= 2 * CWG, "a ring slot must always belong to one consumer warpgroup (phase order)");
    static_assert(CWG >= 1 && CWG <= 4 && (KC == 1 || KC == 2) && 4 * KC % NACC == 0, "bkz instance");
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* ostage = smem + G::CRING;
    float* red = (float*)(ostage + G::OUT_STAGE);
    float* recv = (float*)((uint8_t*)red + G::RED);
    uint64_t* cfull = (uint64_t*)((uint8_t*)recv + G::RECV);
    uint64_t* cempty = cfull + CS;
    uint64_t* rbar = cempty + CS;
    uint64_t* xempty = rbar + 1;                                // x slots: free once their WGMMAs retired
    int32_t* sizes = (int32_t*)(xempty + G::XS);
    int32_t* soff = (int32_t*)((uint8_t*)sizes + G::SIZES);  // this CTA's stage table (NS (KC + 1) entries)
    uint8_t* xring = smem + CS * G::CSLOT;                      // x tile of stage i: slot i % XS

    const int rt = blockIdx.x, ks = SP > 1 ? blockIdx.z : 0;  // ks == %cluster_ctarank: the cluster is (1, 1, SP)
    const int KT = K / 64, NSA = KT / KC;                       // stages over all of K
    const int st0 = SP > 1 ? ks * NSA / SP : 0;                 // this rank's first stage
    const int NS = SP > 1 ? (ks + 1) * NSA / SP - st0 : NSA;    // stages this CTA runs
    if (threadIdx.x == 128 * CWG) {  // the producer: barriers, then stage 0 before any dependent load
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < CS; s++) { mbar_init(cfull + s, 1); mbar_init(cempty + s, 4); }  // one arrive per warp
        for (int s = 0; s < G::XS; s++) mbar_init(xempty + s, 1);
        if (SP > 1) {  // the last rank's: completes once every byte the other ranks push into it has landed
            mbar_init(rbar, 1);
            mbar_expect_tx(rbar, (uint32_t)(ks == SP - 1 ? (SP - 1) * G::UNITS * G::UNIT_FLOATS * 4 : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // stage 0: KC raw-box sizes from the first box (an upper bound on its packed boxes; the buffer is padded);
        // its box sizes and the arrive follow once the offsets are in shared memory
        {
        bkz_expect_tx(cfull, KC * 8192 + G::XB);
        bk_bulk_g2s(smem, wz + first.o0[rt * SP + ks], KC * 8192, cfull);
#pragma unroll
        for (int j = 0; j < KC; j++) tma_2d(xring + j * BN * 128, &tx, (st0 * KC + j) * 64, 0, cfull);
        }
    }
    {   // the CTA's stage table, once, into shared memory: per stage its KC box starts and its end
        const int TBL = (NSA + SP - 1) / SP * (KC + 1);
        const int32_t* boff = off + (size_t)(rt * SP + ks) * TBL;
        for (int e = threadIdx.x; e < NS * (KC + 1); e += blockDim.x) soff[e] = boff[e];
    }
    __syncthreads();
    
    if (SP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if (threadIdx.x >= 128 * CWG) {
        if (threadIdx.x == 128 * CWG) {
            for (int i = PRE ? (NS < (CS < PRE ? CS : PRE) ? NS : (CS < PRE ? CS : PRE)) : 0; i < NS; i++) {
                const int s = i % CS;
                if (i >= CS) mbar_wait(cempty + s, ((i / CS) - 1) & 1);
                const int xs = i % G::XS;
                if (i >= G::XS) mbar_wait(xempty + xs, ((i / G::XS) - 1) & 1);
                uint8_t* cst = smem + s * G::CSLOT;
                const int kb = i;
                const int32_t o0 = soff[kb * (KC + 1)];
#pragma unroll
                for (int j = 0; j < KC; j++) sizes[s * KC + j] = soff[kb * (KC + 1) + j + 1] - soff[kb * (KC + 1) + j];
                const uint32_t bytes = (uint32_t)(soff[kb * (KC + 1) + KC] - o0);
                if (!PRE && i == 0) {  // issued at entry: its sizes are written, now the arrive
                    mbar_arrive(cfull);
                    continue;
                }
                mbar_expect_tx(cfull + s, bytes + G::XB);
                bk_bulk_g2s(cst, wz + o0, bytes, cfull + s);
#pragma unroll
                for (int j = 0; j < KC; j++) tma_2d(xring + xs * G::XB + j * BN * 128, &tx, ((st0 + i) * KC + j) * 64, 0, cfull + s);
            }
        }
        return;
    }
    const int g = threadIdx.x / 128, t = threadIdx.x % 128;
    float accs[NACC][BN / 2];
#pragma unroll
    for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < BN / 2; i++) accs[a][i] = 0.f;
    uint32_t frag[2][KC * 16];  // double-buffered A fragments: stage i decodes into frag[i % 2]
    {
        // lean stage loop (LEAN 1: per-warpgroup instances, LEAN 2: one copy): uniform slot / phase / x-slot counters
        // stepped by CWG (CS % CWG == 0), 32-bit shared addresses, pinned per-thread box offsets.
        const uint32_t a_ring = smem_u32(smem), a_cfull = smem_u32(cfull), a_cempty = smem_u32(cempty);
        const uint32_t a_xempty = smem_u32(xempty), a_sizes = smem_u32(sizes);
        const uint32_t dlo0 = (uint32_t)gmma_desc(xring);  // descriptor low word of x slot 0 (high word 0x40000040)
        const uint32_t o_hdr = bkl_pin((uint32_t)((t / 32) * 16 + (t % 32) / 4)), o_s = bkl_pin(64u + 32u * (uint32_t)t);
        const uint32_t o_n = bkl_pin(64u + 4096u + 16u * (uint32_t)t), o_raw = bkl_pin(6208u + 4u * (uint32_t)(t % 4));
        const uint32_t o_rawbox = bkl_pin(64u * (uint32_t)t);
        auto run = [&](const int GG) {
            int cs = GG, cph = 0, xsl = GG, xprev = 0;
            auto stage = [&](int i, uint32_t* f) {
                bkl_wait(a_cfull + 8u * (uint32_t)cs, (uint32_t)cph);
                const uint32_t cst = a_ring + (uint32_t)cs * (uint32_t)G::CSLOT;
                int sz[KC];
                {
                    const uint2 v = bkl_v2(a_sizes + 8u * (uint32_t)cs);
                    sz[0] = (int)v.x;
                    sz[1] = (int)v.y;
                }
                {  // both boxes' loads first (dev/patch_bkz_fuse2.py)
                    bkz_decode2_a(cst, sz[0], sz[1], f, o_hdr, o_s, o_n, o_raw, o_rawbox);
                }
                fence_frag<KC * 16>(f);
                // the weight slot is decoded into registers: free it now (one arrive per warp)
                __syncwarp();
                if (t % 32 == 0 && i + CS < NS) bkl_arrive(a_cempty + 8u * (uint32_t)cs);
                // The previous stage's WGMMAs (issued before this decode, far shorter than it) are done: free its x slot.
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                if (i >= CWG && t == 0 && i - CWG + G::XS < NS) bkl_arrive(a_xempty + 8u * (uint32_t)xprev);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                const uint32_t dlo = dlo0 + (((uint32_t)xsl * (uint32_t)G::XB) >> 4);
    #pragma unroll
                for (int j = 0; j < KC; j++) {
    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const uint64_t db = ((uint64_t)0x40000040u << 32) | (uint64_t)(dlo + (uint32_t)((j * BN * 128) >> 4) + 2u * k);
                        wgmma_rs(accs[(j * 4 + k) % NACC], f + 16 * j + 4 * k, db, 1);
                    }
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                xprev = xsl;
                cs += CWG;
                if (cs >= CS) { cs -= CS; cph ^= 1; }
                xsl += CWG;
                if (xsl >= G::XS) xsl -= G::XS;
            };
            int i = GG;
            for (; i + CWG < NS; i += 2 * CWG) {
                stage(i, frag[0]);
                fence_frag<KC * 16>(frag[1]);
                stage(i + CWG, frag[1]);
                fence_frag<KC * 16>(frag[0]);
            }
            if (i < NS) stage(i, frag[0]);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        };
        {  // warp-uniform by broadcast (CUTLASS's canonical_warp_group_idx idiom)
            run(__shfl_sync(0xFFFFFFFFu, g, 0));
        }
    }
    fence_frag<KC * 16>(frag[0]);
    fence_frag<KC * 16>(frag[1]);
#pragma unroll
    for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
    float* acc = accs[0];
#pragma unroll
    for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int q = 0; q < BN / 2; q++) acc[q] += accs[a][q];
    if (CWG > 1) {  // the other warpgroups' partials into warpgroup 0 ([warpgroup - 1][q][thread]: conflict-free)
        if (g > 0) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) red[((g - 1) * (BN / 2) + q) * 128 + t] = acc[q];
        }
        asm volatile("bar.sync 2, %0;" :: "r"(128 * CWG) : "memory");
        if (g > 0) return;
        for (int p = 0; p < CWG - 1; p++) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) acc[q] += red[(p * (BN / 2) + q) * 128 + t];
        }
    }
    const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
    const int unit = w;
    if (SP > 1) {
        // Split-K through DSMEM: every rank but the last pushes its FP32 accumulators into the last rank's receive
        // buffer (st.async, completing on its rbar by byte count) and is done; the last rank (the most stages when
        // the split is uneven) adds them and stores every column, so no exchange follows its own loop.
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        constexpr int q = SP - 1;
        if (ks != q) {
            const int slot = ks * G::UNITS + unit;
            const uint32_t rdst = bg_mapa(recv + slot * G::UNIT_FLOATS + l * 4, q), rb = bg_mapa(rbar, q);
#pragma unroll
            for (int j4 = 0; j4 < BN / 8; j4++)
                bg_st_async4(rdst + j4 * 512, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            return;
        }
        bg_wait_cluster(rbar, 0);
        {
            for (int p = 0; p < SP - 1; p++) {
                const float* src = recv + (p * G::UNITS + unit) * G::UNIT_FLOATS + l * 4;
#pragma unroll
                for (int j4 = 0; j4 < BN / 8; j4++) {
                    const float4 v = *(const float4*)(src + j4 * 128);
                    acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
                }
            }
        }
    }
    // acc[4j + q] (warp w, lane l): W row 16 w + l / 4 (+8 for q >= 2) = output column, token 8 j + 2 (l % 4) + (q & 1).
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            *(__nv_bfloat16*)(ostage + (8 * j + 2 * (l % 4) + (q & 1)) * G::OP + (16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                __float2bfloat16(acc[4 * j + q]);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int col0 = rt * 64;
#pragma unroll 4
    for (int e = threadIdx.x; e < BN * 8; e += 128) {
        const int tok = e / 8, ch = e % 8;
        if (tok < M)
            *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(ostage + tok * G::OP + ch * 16);
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}
// proj_bkz_sm's stage table is longer than proj_bkz's offsets: (K / 64 / KC) (KC + 1) + 1 entries instead of K / 64 + 1
static int bkz_sm_extra(int K, int KC) { return ((K / 64 / KC * (KC + 1) + 1) * 4 + 7) / 8 * 8 - ((K / 64 + 1) * 4 + 7) / 8 * 8; }

// host launcher (from BKZ_SM_LAUNCHF: grid (N / 64, 1, SP), cluster (1, 1, SP), the CTAs' first-box offsets as a
// kernel parameter)
void run(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 8192, K = 4096;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 16 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                off.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == Nout, "unpooler_m16: operands");
    TORCH_CHECK(first.numel() == (Nout / 64) * SP && first.device().is_cpu() && first.scalar_type() == at::kInt,
                "unpooler_m16: first offsets");
    const int smem = BkzShape::smem_bytes(K) + bkz_sm_extra(K, KC);
    static bool attr_ = false;
    if (!attr_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    BkzFirst p = {};
    for (int i = 0; i < (Nout / 64) * SP; i++) p.o0[i] = first.data_ptr<int32_t>()[i];
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, BN);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Nout / 64, 1, SP);
    cfg.blockDim = dim3(BkzShape::THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = SP;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (const int32_t*)off.data_ptr(), p, tx,
                                      (__nv_bfloat16*)out.data_ptr(), M, Nout, K));
}

}  // namespace c_unpooler_m16

// ===== case unpooler_m32: proj_bkz_sm<32, 8, 2, 2, 1, 2, 3, 0, 0> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_unpooler_m32 {
constexpr int BN = 32;
constexpr int CS = 8;
constexpr int KC = 2;
constexpr int CWG = 2;
constexpr int SP = 1;
constexpr int NACC = 2;
constexpr int LEAN = 3;
constexpr int PRE = 0;
constexpr int FMT = 0;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t bg_mapa(const void* local, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}
// 16 bytes into another CTA's shared memory, completing on that CTA's mbarrier by byte count (no fence needed).
__device__ __forceinline__ void bg_st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bg_wait_cluster(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
// ---- bulk-fed swapped WGMMA engine ("bk"): see tools/make_bk_variant.py.
__device__ __forceinline__ void bk_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// ---- compressed bulk-fed swapped WGMMA engine ("bkz"), register-A form: see tools/make_bkz_variant.py, tools/bkz.py.
__device__ __forceinline__ uint32_t bkz_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Four BF16 words from four sign/mantissa bytes s and four exponent bytes e: w = sign << 15 | e << 7 | mantissa.
__device__ __forceinline__ void bkz_words(uint32_t s, uint32_t e, uint32_t& w01, uint32_t& w23) {
    const uint32_t lo = bkz_bitsel(e << 7, s, 0x80808080u);  // low bytes: e & 1, mantissa
    const uint32_t hi = bkz_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, e >> 1
    w01 = __byte_perm(lo, hi, 0x5140);
    w23 = __byte_perm(lo, hi, 0x7362);
}
// BKZ2b (dev/patch_bkz2b.py): eight elements' A-fragment words from their low bytes (loA: elements 0-3, loB: 4-7),
// their nibble word nw (bits 0-2 gA, 3 sB, 4-6 gB, 7 sA per byte) and the rows' high-byte bases c4 (bytes C', C', C'', C'').
__device__ __forceinline__ void bkz2b_words(uint32_t loA, uint32_t loB, uint32_t nw, uint32_t c4, uint32_t* f) {
    const uint32_t hiA = c4 + (nw & 0x87878787u);
    const uint32_t hiB = c4 + ((nw >> 4) & 0x07070707u) + ((nw << 4) & 0x80808080u);
    f[0] = __byte_perm(loA, hiA, 0x5140);
    f[1] = __byte_perm(loA, hiA, 0x7362);
    f[2] = __byte_perm(loB, hiB, 0x5140);
    f[3] = __byte_perm(loB, hiB, 0x7362);
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
template <int R> __device__ __forceinline__ void fence_frag(uint32_t* a) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
// ---- lean bkz consumer helpers (dev/patch_bkz_percase.py): 32-bit shared addresses, pinned thread constants
__device__ __forceinline__ uint32_t bkl_pin(uint32_t v) {  // an opaque copy: ptxas keeps it, cannot recompute it
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u8(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint2 bkl_v2(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint4 bkl_v4(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void bkl_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bkl_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// ---- fused two-box decode (dev/patch_bkz_fuse2.py): both boxes' shared loads first, straight-line decode, then the
// rare raw-box / raw-row patches; same output as bkz_decode_frag_a on each box
__device__ __forceinline__ void bkz_words_box_a(uint32_t h0, uint32_t h1, uint4 s0, uint4 s1, uint4 n, uint32_t* f) {
    const uint32_t b4 = __byte_perm(h0, h1, 0x4400);
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const uint32_t nw[4] = {n.x, n.y, n.z, n.w};
    {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            bkz_words(sw[2 * q], b4 - (nw[q] & 0x0F0F0F0Fu), f[4 * q], f[4 * q + 1]);
            bkz_words(sw[2 * q + 1], b4 - ((nw[q] >> 4) & 0x0F0F0F0Fu), f[4 * q + 2], f[4 * q + 3]);
        }
    }
}
__device__ __forceinline__ void bkz_patch_a(uint32_t cbox, int size, uint32_t h0, uint32_t h1, uint32_t* f,
                                            uint32_t o_raw, uint32_t o_rawbox) {
    if (size == 8192) {  // raw box: the fragments verbatim
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 v = bkl_v4(cbox + o_rawbox + 16 * j);
            f[4 * j] = v.x; f[4 * j + 1] = v.y; f[4 * j + 2] = v.z; f[4 * j + 3] = v.w;
        }
        return;
    }
    if (h0 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h0 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q] = bkl_u32(rr + 32 * q); f[4 * q + 2] = bkl_u32(rr + 32 * q + 16); }
    }
    if (h1 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h1 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q + 1] = bkl_u32(rr + 32 * q); f[4 * q + 3] = bkl_u32(rr + 32 * q + 16); }
    }
}
__device__ __forceinline__ void bkz_decode2_a(uint32_t c0, int sz0, int sz1, uint32_t* f, uint32_t o_hdr, uint32_t o_s,
                                              uint32_t o_n, uint32_t o_raw, uint32_t o_rawbox) {
    const uint32_t c1 = c0 + (uint32_t)sz0;
    const uint32_t h00 = bkl_u8(c0 + o_hdr), h01 = bkl_u8(c0 + o_hdr + 8);
    const uint32_t h10 = bkl_u8(c1 + o_hdr), h11 = bkl_u8(c1 + o_hdr + 8);
    const uint4 s00 = bkl_v4(c0 + o_s), s01 = bkl_v4(c0 + o_s + 16), n0 = bkl_v4(c0 + o_n);
    const uint4 s10 = bkl_v4(c1 + o_s), s11 = bkl_v4(c1 + o_s + 16), n1 = bkl_v4(c1 + o_n);
    bkz_words_box_a(h00, h01, s00, s01, n0, f);
    bkz_words_box_a(h10, h11, s10, s11, n1, f + 16);
    if (sz0 != 6208) bkz_patch_a(c0, sz0, h00, h01, f, o_raw, o_rawbox);  // warpgroup-uniform branch (box sizes)
    if (sz1 != 6208) bkz_patch_a(c1, sz1, h10, h11, f + 16, o_raw, o_rawbox);
}
// the largest x ring (cs .. xs slots) that fits beside the weight ring and the rest of shared memory
__host__ __device__ constexpr int bkz_xs_fit(int cs, int fixed, int xb, int xs) {
    return fixed + xs * (xb + 8) <= 227 * 1024 || xs <= cs ? xs : bkz_xs_fit(cs, fixed, xb, xs - 1);
}
struct BkzShape {
    static constexpr int UNITS = 4;                           // 16-row x BN units (one per consumer warp), all owned by rank SP - 1
    static constexpr int UNIT_FLOATS = 16 * BN;
    static constexpr int RECV = SP > 1 ? (SP - 1) * UNITS * UNIT_FLOATS * 4 : 0;
    static constexpr int CB = KC * 8192;                      // compressed capacity per stage (a raw box is 8 KB)
    static constexpr int XB = KC * BN * 128;                  // x per stage
    static constexpr int CSLOT = CB;                          // weight slot: freed once decoded
    static constexpr int OP_ = 128 + 16;
    static constexpr int REST = ((BN * OP_ + 1023) / 1024) * 1024 + (CWG - 1) * 128 * (BN / 2) * 4 +
                                (SP > 1 ? (SP - 1) * 4 * 16 * BN * 4 : 0) + (2 * CS + 1) * 8 +
                                ((CS * KC * 4 + 7) / 8) * 8 + 520;  // the rest of smem_bytes at K = 8192
    static constexpr int XS = bkz_xs_fit(CS, CS * CB + REST, XB, CS + CWG);  // x slots: held until their WGMMAs retire
    static constexpr int CRING = CS * CSLOT + XS * XB;
    static constexpr int OP = 128 + 16;                       // staged BF16 token row pitch (64 columns + 16 bytes)
    static constexpr int OUT_STAGE = ((BN * OP + 1023) / 1024) * 1024;
    static constexpr int THREADS = 128 * CWG + 32;
    static constexpr int RED = (CWG - 1) * 128 * (BN / 2) * 4;  // the other warpgroups' FP32 partials
    static constexpr int SIZES = ((CS * KC * 4 + 7) / 8) * 8;  // int32 box sizes per slot (producer-written)
    static __host__ __device__ constexpr int smem_bytes(int K) {
        return CRING + OUT_STAGE + RED + RECV + (2 * CS + 1 + XS) * 8 + SIZES + ((K / 64 + 1) * 4 + 7) / 8 * 8;
    }
};
// Threads 0..128 CWG - 1: the consumer warpgroups (W rows 64 rt.., BN tokens; warpgroup g runs stages g, g + CWG, ...);
// the last warp: the producer (one thread issues).
struct BkzFirst { int32_t o0[160]; };
// per CTA (rt SP + ks): byte offset of its first box (prepare)
struct BkzPre { int32_t o[160 * 37]; };
__device__ __forceinline__ void bkz_expect_tx(uint64_t* bar, uint32_t bytes) {  // expect bytes, no arrive
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

// proj_bkz on stage-major boxes (prepare: bkz_stage_major): `off` holds per-CTA stage tables [CTA][stage][KC box
// starts, stage end] instead of the boxes' offsets; everything else as proj_bkz.
__global__ void __launch_bounds__(128 * CWG + 32, 1) kern(const uint8_t* __restrict__ wz, const int32_t* __restrict__ off,
                                                              const __grid_constant__ BkzFirst first,
                                                              const __grid_constant__ CUtensorMap tx,
                                                              __nv_bfloat16* __restrict__ out, int M, int Nout, int K) {
    using G = BkzShape;
    static_assert(CS % CWG == 0 && CS >= 2 * CWG, "a ring slot must always belong to one consumer warpgroup (phase order)");
    static_assert(CWG >= 1 && CWG <= 4 && (KC == 1 || KC == 2) && 4 * KC % NACC == 0, "bkz instance");
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* ostage = smem + G::CRING;
    float* red = (float*)(ostage + G::OUT_STAGE);
    float* recv = (float*)((uint8_t*)red + G::RED);
    uint64_t* cfull = (uint64_t*)((uint8_t*)recv + G::RECV);
    uint64_t* cempty = cfull + CS;
    uint64_t* rbar = cempty + CS;
    uint64_t* xempty = rbar + 1;                                // x slots: free once their WGMMAs retired
    int32_t* sizes = (int32_t*)(xempty + G::XS);
    int32_t* soff = (int32_t*)((uint8_t*)sizes + G::SIZES);  // this CTA's stage table (NS (KC + 1) entries)
    uint8_t* xring = smem + CS * G::CSLOT;                      // x tile of stage i: slot i % XS

    const int rt = blockIdx.x, ks = SP > 1 ? blockIdx.z : 0;  // ks == %cluster_ctarank: the cluster is (1, 1, SP)
    const int KT = K / 64, NSA = KT / KC;                       // stages over all of K
    const int st0 = SP > 1 ? ks * NSA / SP : 0;                 // this rank's first stage
    const int NS = SP > 1 ? (ks + 1) * NSA / SP - st0 : NSA;    // stages this CTA runs
    if (threadIdx.x == 128 * CWG) {  // the producer: barriers, then stage 0 before any dependent load
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < CS; s++) { mbar_init(cfull + s, 1); mbar_init(cempty + s, 4); }  // one arrive per warp
        for (int s = 0; s < G::XS; s++) mbar_init(xempty + s, 1);
        if (SP > 1) {  // the last rank's: completes once every byte the other ranks push into it has landed
            mbar_init(rbar, 1);
            mbar_expect_tx(rbar, (uint32_t)(ks == SP - 1 ? (SP - 1) * G::UNITS * G::UNIT_FLOATS * 4 : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        // stage 0: KC raw-box sizes from the first box (an upper bound on its packed boxes; the buffer is padded);
        // its box sizes and the arrive follow once the offsets are in shared memory
        {
        bkz_expect_tx(cfull, KC * 8192 + G::XB);
        bk_bulk_g2s(smem, wz + first.o0[rt * SP + ks], KC * 8192, cfull);
#pragma unroll
        for (int j = 0; j < KC; j++) tma_2d(xring + j * BN * 128, &tx, (st0 * KC + j) * 64, 0, cfull);
        }
    }
    {   // the CTA's stage table, once, into shared memory: per stage its KC box starts and its end
        const int TBL = (NSA + SP - 1) / SP * (KC + 1);
        const int32_t* boff = off + (size_t)(rt * SP + ks) * TBL;
        for (int e = threadIdx.x; e < NS * (KC + 1); e += blockDim.x) soff[e] = boff[e];
    }
    __syncthreads();
    
    if (SP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if (threadIdx.x >= 128 * CWG) {
        if (threadIdx.x == 128 * CWG) {
            for (int i = PRE ? (NS < (CS < PRE ? CS : PRE) ? NS : (CS < PRE ? CS : PRE)) : 0; i < NS; i++) {
                const int s = i % CS;
                if (i >= CS) mbar_wait(cempty + s, ((i / CS) - 1) & 1);
                const int xs = i % G::XS;
                if (i >= G::XS) mbar_wait(xempty + xs, ((i / G::XS) - 1) & 1);
                uint8_t* cst = smem + s * G::CSLOT;
                const int kb = i;
                const int32_t o0 = soff[kb * (KC + 1)];
#pragma unroll
                for (int j = 0; j < KC; j++) sizes[s * KC + j] = soff[kb * (KC + 1) + j + 1] - soff[kb * (KC + 1) + j];
                const uint32_t bytes = (uint32_t)(soff[kb * (KC + 1) + KC] - o0);
                if (!PRE && i == 0) {  // issued at entry: its sizes are written, now the arrive
                    mbar_arrive(cfull);
                    continue;
                }
                mbar_expect_tx(cfull + s, bytes + G::XB);
                bk_bulk_g2s(cst, wz + o0, bytes, cfull + s);
#pragma unroll
                for (int j = 0; j < KC; j++) tma_2d(xring + xs * G::XB + j * BN * 128, &tx, ((st0 + i) * KC + j) * 64, 0, cfull + s);
            }
        }
        return;
    }
    const int g = threadIdx.x / 128, t = threadIdx.x % 128;
    float accs[NACC][BN / 2];
#pragma unroll
    for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < BN / 2; i++) accs[a][i] = 0.f;
    uint32_t frag[2][KC * 16];  // double-buffered A fragments: stage i decodes into frag[i % 2]
    {
        // lean stage loop (LEAN 1: per-warpgroup instances, LEAN 2: one copy): uniform slot / phase / x-slot counters
        // stepped by CWG (CS % CWG == 0), 32-bit shared addresses, pinned per-thread box offsets.
        const uint32_t a_ring = smem_u32(smem), a_cfull = smem_u32(cfull), a_cempty = smem_u32(cempty);
        const uint32_t a_xempty = smem_u32(xempty), a_sizes = smem_u32(sizes);
        const uint32_t dlo0 = (uint32_t)gmma_desc(xring);  // descriptor low word of x slot 0 (high word 0x40000040)
        const uint32_t o_hdr = bkl_pin((uint32_t)((t / 32) * 16 + (t % 32) / 4)), o_s = bkl_pin(64u + 32u * (uint32_t)t);
        const uint32_t o_n = bkl_pin(64u + 4096u + 16u * (uint32_t)t), o_raw = bkl_pin(6208u + 4u * (uint32_t)(t % 4));
        const uint32_t o_rawbox = bkl_pin(64u * (uint32_t)t);
        auto run = [&](const int GG) {
            int cs = GG, cph = 0, xsl = GG, xprev = 0;
            auto stage = [&](int i, uint32_t* f) {
                bkl_wait(a_cfull + 8u * (uint32_t)cs, (uint32_t)cph);
                const uint32_t cst = a_ring + (uint32_t)cs * (uint32_t)G::CSLOT;
                int sz[KC];
                {
                    const uint2 v = bkl_v2(a_sizes + 8u * (uint32_t)cs);
                    sz[0] = (int)v.x;
                    sz[1] = (int)v.y;
                }
                {  // both boxes' loads first (dev/patch_bkz_fuse2.py)
                    bkz_decode2_a(cst, sz[0], sz[1], f, o_hdr, o_s, o_n, o_raw, o_rawbox);
                }
                fence_frag<KC * 16>(f);
                // the weight slot is decoded into registers: free it now (one arrive per warp)
                __syncwarp();
                if (t % 32 == 0 && i + CS < NS) bkl_arrive(a_cempty + 8u * (uint32_t)cs);
                // The previous stage's WGMMAs (issued before this decode, far shorter than it) are done: free its x slot.
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                if (i >= CWG && t == 0 && i - CWG + G::XS < NS) bkl_arrive(a_xempty + 8u * (uint32_t)xprev);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                const uint32_t dlo = dlo0 + (((uint32_t)xsl * (uint32_t)G::XB) >> 4);
    #pragma unroll
                for (int j = 0; j < KC; j++) {
    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const uint64_t db = ((uint64_t)0x40000040u << 32) | (uint64_t)(dlo + (uint32_t)((j * BN * 128) >> 4) + 2u * k);
                        wgmma_rs(accs[(j * 4 + k) % NACC], f + 16 * j + 4 * k, db, 1);
                    }
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
                for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
                xprev = xsl;
                cs += CWG;
                if (cs >= CS) { cs -= CS; cph ^= 1; }
                xsl += CWG;
                if (xsl >= G::XS) xsl -= G::XS;
            };
            int i = GG;
            for (; i + CWG < NS; i += 2 * CWG) {
                stage(i, frag[0]);
                fence_frag<KC * 16>(frag[1]);
                stage(i + CWG, frag[1]);
                fence_frag<KC * 16>(frag[0]);
            }
            if (i < NS) stage(i, frag[0]);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        };
        {  // warp-uniform by broadcast (CUTLASS's canonical_warp_group_idx idiom)
            run(__shfl_sync(0xFFFFFFFFu, g, 0));
        }
    }
    fence_frag<KC * 16>(frag[0]);
    fence_frag<KC * 16>(frag[1]);
#pragma unroll
    for (int a = 0; a < NACC; a++) fence_acc<BN / 2>(accs[a]);
    float* acc = accs[0];
#pragma unroll
    for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int q = 0; q < BN / 2; q++) acc[q] += accs[a][q];
    if (CWG > 1) {  // the other warpgroups' partials into warpgroup 0 ([warpgroup - 1][q][thread]: conflict-free)
        if (g > 0) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) red[((g - 1) * (BN / 2) + q) * 128 + t] = acc[q];
        }
        asm volatile("bar.sync 2, %0;" :: "r"(128 * CWG) : "memory");
        if (g > 0) return;
        for (int p = 0; p < CWG - 1; p++) {
#pragma unroll
            for (int q = 0; q < BN / 2; q++) acc[q] += red[(p * (BN / 2) + q) * 128 + t];
        }
    }
    const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
    const int unit = w;
    if (SP > 1) {
        // Split-K through DSMEM: every rank but the last pushes its FP32 accumulators into the last rank's receive
        // buffer (st.async, completing on its rbar by byte count) and is done; the last rank (the most stages when
        // the split is uneven) adds them and stores every column, so no exchange follows its own loop.
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        constexpr int q = SP - 1;
        if (ks != q) {
            const int slot = ks * G::UNITS + unit;
            const uint32_t rdst = bg_mapa(recv + slot * G::UNIT_FLOATS + l * 4, q), rb = bg_mapa(rbar, q);
#pragma unroll
            for (int j4 = 0; j4 < BN / 8; j4++)
                bg_st_async4(rdst + j4 * 512, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            return;
        }
        bg_wait_cluster(rbar, 0);
        {
            for (int p = 0; p < SP - 1; p++) {
                const float* src = recv + (p * G::UNITS + unit) * G::UNIT_FLOATS + l * 4;
#pragma unroll
                for (int j4 = 0; j4 < BN / 8; j4++) {
                    const float4 v = *(const float4*)(src + j4 * 128);
                    acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
                }
            }
        }
    }
    // acc[4j + q] (warp w, lane l): W row 16 w + l / 4 (+8 for q >= 2) = output column, token 8 j + 2 (l % 4) + (q & 1).
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            *(__nv_bfloat16*)(ostage + (8 * j + 2 * (l % 4) + (q & 1)) * G::OP + (16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                __float2bfloat16(acc[4 * j + q]);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int col0 = rt * 64;
#pragma unroll 4
    for (int e = threadIdx.x; e < BN * 8; e += 128) {
        const int tok = e / 8, ch = e % 8;
        if (tok < M)
            *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(ostage + tok * G::OP + ch * 16);
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}
// proj_bkz_sm's stage table is longer than proj_bkz's offsets: (K / 64 / KC) (KC + 1) + 1 entries instead of K / 64 + 1
static int bkz_sm_extra(int K, int KC) { return ((K / 64 / KC * (KC + 1) + 1) * 4 + 7) / 8 * 8 - ((K / 64 + 1) * 4 + 7) / 8 * 8; }

// host launcher (from BKZ_SM_LAUNCHF: grid (N / 64, 1, SP), cluster (1, 1, SP), the CTAs' first-box offsets as a
// kernel parameter)
void run(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 8192, K = 4096;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 32 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                off.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == Nout, "unpooler_m32: operands");
    TORCH_CHECK(first.numel() == (Nout / 64) * SP && first.device().is_cpu() && first.scalar_type() == at::kInt,
                "unpooler_m32: first offsets");
    const int smem = BkzShape::smem_bytes(K) + bkz_sm_extra(K, KC);
    static bool attr_ = false;
    if (!attr_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    BkzFirst p = {};
    for (int i = 0; i < (Nout / 64) * SP; i++) p.o0[i] = first.data_ptr<int32_t>()[i];
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, BN);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Nout / 64, 1, SP);
    cfg.blockDim = dim3(BkzShape::THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = SP;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (const int32_t*)off.data_ptr(), p, tx,
                                      (__nv_bfloat16*)out.data_ptr(), M, Nout, K));
}

}  // namespace c_unpooler_m32

// ===== case router_m1: router_row8_kernel<1024, 1> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_router_m1 {
constexpr int THREADS = 1024;
constexpr int MAXM = 1;

#ifdef NO_L2_HINT
#define W_LOAD "ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
#else
#define W_LOAD "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
#endif
__device__ __forceinline__ uint4 ld_stream(const void* p) {
    uint4 r;
    asm volatile(W_LOAD : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint4 ld_x(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
// ---- router_row: the router in FP32 (SIMT FMA on the FP32 weights), RPC output rows per CTA over all K, every token.
constexpr int RROW_K = 8192;
// ---- rk8: rk with 3 bytes per router weight (BF16 hi' + one lo byte, see dev/patch_rk8.py).
__device__ __forceinline__ uint32_t rk8_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Two lo fragment words (4 BF16) from their 4 lo bytes s (sign | 7 mantissa bits, byte i = weight i) and the hi'
// fragment words ha (weights 0, 1) and hb (weights 2, 3): lo's exponent = hi''s exponent - 7.
__device__ __forceinline__ void rk8_lo(uint32_t s, uint32_t ha, uint32_t hb, uint32_t& la, uint32_t& lb) {
    const uint32_t e = __byte_perm(ha >> 7, hb >> 7, 0x6420) - 0x07070707u;  // 4 exponent bytes (all >= 8)
    const uint32_t l = rk8_bitsel(e << 7, s, 0x80808080u);  // low bytes: exponent bit 0, mantissa
    const uint32_t h = rk8_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, exponent >> 1
    la = __byte_perm(l, h, 0x5140);
    lb = __byte_perm(l, h, 0x7362);
}
// router_row8: router_row (m <= 8, one row per CTA, FP32 FMAs) on the 3-byte weights, row-major per row: 8192 hi'
// (BF16) then 8192 lo bytes; thread t takes weights 8 t .. 8 t + 7 and rebuilds each FP32 weight as hi' + lo (exact).
__device__ __forceinline__ uint2 ld_lo8(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

__global__ void __launch_bounds__(THREADS) kern(const uint8_t* __restrict__ W8,
                                                              const __nv_bfloat16* __restrict__ X,
                                                              float* __restrict__ out, int M, int N) {
    static_assert(THREADS * 8 == RROW_K, "one 8-weight chunk per thread");
    constexpr int WARPS = THREADS / 32;
    const int row = blockIdx.x, tid = threadIdx.x;
    const uint8_t* base = W8 + (size_t)row * (RROW_K * 3);
    const uint4 h = ld_stream(base + tid * 16);
    const uint2 lb = ld_lo8(base + RROW_K * 2 + tid * 8);
    uint32_t lw[4];
    rk8_lo(lb.x, h.x, h.y, lw[0], lw[1]);
    rk8_lo(lb.y, h.z, h.w, lw[2], lw[3]);
    const uint32_t hw[4] = {h.x, h.y, h.z, h.w};
    float wf[8];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        wf[2 * q] = __uint_as_float(hw[q] << 16) + __uint_as_float(lw[q] << 16);
        wf[2 * q + 1] = __uint_as_float(hw[q] & 0xffff0000u) + __uint_as_float(lw[q] & 0xffff0000u);
    }
    float acc[MAXM];
#pragma unroll
    for (int j = 0; j < MAXM; j++) {
        acc[j] = 0.f;
        if (j >= M) continue;
        const uint4 xv = ld_x(X + (size_t)j * RROW_K + tid * 8);
        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            a = fmaf(wf[2 * q], __uint_as_float(xw[q] << 16), a);
            a = fmaf(wf[2 * q + 1], __uint_as_float(xw[q] & 0xffff0000u), a);
        }
        acc[j] = a;
    }
    __shared__ float red[WARPS][MAXM];
#pragma unroll
    for (int j = 0; j < MAXM; j++) {
        float v = acc[j];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (tid % 32 == 0) red[tid / 32][j] = v;
    }
    __syncthreads();
    if (tid < MAXM && tid < M) {
        float sum = 0.f;
#pragma unroll
        for (int q = 0; q < WARPS; q++) sum += red[q][tid];
        out[(size_t)tid * N + row] = sum;
    }
}


// host launcher (from router_row8: one CTA per output row)
void run(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    const int M = (int)x.size(0), N = (int)out.size(1);
    TORCH_CHECK(M == 1 && x.size(1) == RROW_K && w.numel() == (int64_t)N * RROW_K * 3 && w.scalar_type() == at::kByte &&
                out.scalar_type() == at::kFloat && x.is_contiguous() && out.is_contiguous(), "router_m1: operands");
    kern<<<N, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
                                                             (float*)out.data_ptr(), M, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace c_router_m1

// ===== case router_m8: router_mma8_kernel<1, 1, 1, 16, 8, 1> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_router_m8 {
constexpr int NT = 1;
constexpr int MT = 1;
constexpr int RW = 1;
constexpr int KW = 16;
constexpr int C = 8;
constexpr int RED = 1;

#ifdef NO_L2_HINT
#define W_LOAD "ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
#else
#define W_LOAD "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
#endif
__device__ __forceinline__ uint4 ld_stream(const void* p) {
    uint4 r;
    asm volatile(W_LOAD : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint4 ld_x(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
// ---- rk: the router on mma.sync with the BF16 hi + lo pair, cluster split-K reduced through DSMEM.
constexpr int RK_K = 8192, RK_S = RK_K / 32, RK_N = 256;
// ---- rk8: rk with 3 bytes per router weight (BF16 hi' + one lo byte, see dev/patch_rk8.py).
__device__ __forceinline__ uint32_t rk8_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Two lo fragment words (4 BF16) from their 4 lo bytes s (sign | 7 mantissa bits, byte i = weight i) and the hi'
// fragment words ha (weights 0, 1) and hb (weights 2, 3): lo's exponent = hi''s exponent - 7.
__device__ __forceinline__ void rk8_lo(uint32_t s, uint32_t ha, uint32_t hb, uint32_t& la, uint32_t& lb) {
    const uint32_t e = __byte_perm(ha >> 7, hb >> 7, 0x6420) - 0x07070707u;  // 4 exponent bytes (all >= 8)
    const uint32_t l = rk8_bitsel(e << 7, s, 0x80808080u);  // low bytes: exponent bit 0, mantissa
    const uint32_t h = rk8_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, exponent >> 1
    la = __byte_perm(l, h, 0x5140);
    lb = __byte_perm(l, h, 0x7362);
}

__global__ void __launch_bounds__(RW * KW * 32) kern(const __nv_bfloat16* __restrict__ W,
                                                                  const __nv_bfloat16* __restrict__ W2,
                                                                  const __nv_bfloat16* __restrict__ X,
                                                                  float* __restrict__ out, int M) {
    constexpr int SW = RK_S / (C * KW);  // k steps per warp
    static_assert(SW * C * KW == RK_S && SW >= 1, "k steps must split evenly");
    constexpr int ROWS = RW * MT * 16, TOK = NT * 8, THREADS = RW * KW * 32;
    constexpr int P = ROWS + 4, Q = (TOK * ROWS + C - 1) / C;
    const int tb = blockIdx.x, rt = blockIdx.y, ks = blockIdx.z;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int wr = warp % RW, wk = warp / RW;
    const int tok0 = tb * TOK;
    const int ntok = min(M - tok0, TOK);
    const int nel = ntok * ROWS;  // the same in every rank of the cluster
    const int s0 = (ks * KW + wk) * SW;
    const int tile0 = (rt * ROWS + wr * MT * 16) / 16;
    const uint32_t me = cluster_rank();
    // Shared memory: part[KW][TOK * P] (the kw warps' partials, rows fastest, padded), inbox[C][Q], mbarrier.
    extern __shared__ __align__(16) float rk_smem[];
    float (*part)[TOK * P] = (float (*)[TOK * P])rk_smem;
    float* inbox = rk_smem + KW * TOK * P;
    uint64_t* bar = (uint64_t*)(inbox + ((C * Q + 1) & ~1));
    if (RED == 1 && threadIdx.x == 0) {
        // This rank owns elements me, me + C, ...: C senders store 4 bytes per owned element.
        const int mine = nel > (int)me ? (nel - (int)me + C - 1) / C : 0;
        mbar_init(bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        mbar_expect_tx(bar, (uint32_t)(mine * C * 4));
    }
    if (RED == 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");  // publishes the mbarrier
    else asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    uint4 a[SW][MT][2], l8[SW][MT], b[SW][NT];
#pragma unroll
    for (int s = 0; s < SW; s++)
#pragma unroll
        for (int i = 0; i < MT; i++) {  // unit: 1024 bytes of hi' fragments, then 512 lo bytes
            const uint8_t* unit = reinterpret_cast<const uint8_t*>(W) + ((size_t)(tile0 + i) * RK_S + s0 + s) * 1536;
            a[s][i][0] = ld_stream(unit + lane * 16);
            a[s][i][1] = ld_stream(unit + 512 + lane * 16);
            l8[s][i] = ld_stream(unit + 1024 + lane * 16);
        }
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = j * 8 + g;
        const __nv_bfloat16* xp = X + (size_t)(tok0 + tok) * RK_K + s0 * 32 + 8 * t;
#pragma unroll
        for (int s = 0; s < SW; s++) b[s][j] = tok < ntok ? ld_x(xp + s * 32) : make_uint4(0, 0, 0, 0);
    }
    uint4 a2[SW][MT][2];  // the lo fragments, decoded from the lo bytes and the hi' exponents
#pragma unroll
    for (int s = 0; s < SW; s++)
#pragma unroll
        for (int i = 0; i < MT; i++) {
            rk8_lo(l8[s][i].x, a[s][i][0].x, a[s][i][0].y, a2[s][i][0].x, a2[s][i][0].y);
            rk8_lo(l8[s][i].y, a[s][i][0].z, a[s][i][0].w, a2[s][i][0].z, a2[s][i][0].w);
            rk8_lo(l8[s][i].z, a[s][i][1].x, a[s][i][1].y, a2[s][i][1].x, a2[s][i][1].y);
            rk8_lo(l8[s][i].w, a[s][i][1].z, a[s][i][1].w, a2[s][i][1].z, a2[s][i][1].w);
        }
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;
#pragma unroll
    for (int s = 0; s < SW; s++)
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const uint4 lo = a[s][i][0], hi = a[s][i][1], x = b[s][j];
                const uint4 lo2 = a2[s][i][0], hi2 = a2[s][i][1];
                mma(acc[i][j], lo.x, hi.x, lo.y, hi.y, x.x, x.y);
                mma(acc[i][j], lo.z, hi.z, lo.w, hi.w, x.z, x.w);
                mma(acc[i][j], lo2.x, hi2.x, lo2.y, hi2.y, x.x, x.y);
                mma(acc[i][j], lo2.z, hi2.z, lo2.w, hi2.w, x.z, x.w);
            }

#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const int lrow = wr * MT * 16 + i * 16 + g + (r >= 2 ? 8 : 0), tok = j * 8 + 2 * t + (r & 1);
                part[wk][tok * P + lrow] = acc[i][j][r];
            }
    __syncthreads();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every rank started (and its mbarrier is set)
    for (int e = threadIdx.x; e < nel; e += THREADS) {
        const int idx = (e / ROWS) * P + e % ROWS;
        float v = part[0][idx];
#pragma unroll
        for (int q = 1; q < KW; q++) v += part[q][idx];
        uint32_t remote;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote)
                     : "r"(smem_u32(inbox + me * Q + e / C)), "r"((uint32_t)(e % C)));
        if (RED == 1) {
            uint32_t rbar;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(smem_u32(bar)), "r"((uint32_t)(e % C)));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                         :: "r"(remote), "f"(v), "r"(rbar) : "memory");
        } else {
            asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote), "f"(v) : "memory");
        }
    }
    if (RED == 1) mbar_wait(bar, 0);  // every sender's bytes have landed here
    else cluster_sync();
    for (int k = threadIdx.x; k * C + (int)me < nel; k += THREADS) {
        const int e = k * C + me;
        float v = inbox[k];
#pragma unroll
        for (int q = 1; q < C; q++) v += inbox[q * Q + k];
        out[(size_t)(tok0 + e / ROWS) * RK_N + rt * ROWS + e % ROWS] = v;
    }
}


// host launcher (from RK8_LAUNCH: grid (token tiles, 256 / rows per CTA, C), cluster (1, 1, C))
void run(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 8 && x.size(1) == RK_K && w.numel() == (int64_t)RK_N * RK_K * 3 && w.scalar_type() == at::kByte &&
                x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kFloat && w.is_contiguous() &&
                x.is_contiguous() && out.is_contiguous(), "router_m8: operands");
    constexpr int Q_ = (NT * 8 * RW * MT * 16 + C - 1) / C;
    constexpr int smem = (KW * NT * 8 * (RW * MT * 16 + 4) + ((C * Q_ + 1) & ~1)) * 4 + 16;
    static bool attr_ = false;
    if (!attr_) {
        if (C > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        if (smem > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((M + NT * 8 - 1) / (NT * 8), 256 / (RW * MT * 16), C);
    cfg.blockDim = dim3(RW * KW * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = C;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)w.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),
                                      (const __nv_bfloat16*)x.data_ptr(), (float*)out.data_ptr(), M));
}

}  // namespace c_router_m8

// ===== case router_m16: router_mma8_kernel<2, 1, 2, 16, 8, 1> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_router_m16 {
constexpr int NT = 2;
constexpr int MT = 1;
constexpr int RW = 2;
constexpr int KW = 16;
constexpr int C = 8;
constexpr int RED = 1;

#ifdef NO_L2_HINT
#define W_LOAD "ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
#else
#define W_LOAD "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
#endif
__device__ __forceinline__ uint4 ld_stream(const void* p) {
    uint4 r;
    asm volatile(W_LOAD : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint4 ld_x(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
// ---- rk: the router on mma.sync with the BF16 hi + lo pair, cluster split-K reduced through DSMEM.
constexpr int RK_K = 8192, RK_S = RK_K / 32, RK_N = 256;
// ---- rk8: rk with 3 bytes per router weight (BF16 hi' + one lo byte, see dev/patch_rk8.py).
__device__ __forceinline__ uint32_t rk8_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Two lo fragment words (4 BF16) from their 4 lo bytes s (sign | 7 mantissa bits, byte i = weight i) and the hi'
// fragment words ha (weights 0, 1) and hb (weights 2, 3): lo's exponent = hi''s exponent - 7.
__device__ __forceinline__ void rk8_lo(uint32_t s, uint32_t ha, uint32_t hb, uint32_t& la, uint32_t& lb) {
    const uint32_t e = __byte_perm(ha >> 7, hb >> 7, 0x6420) - 0x07070707u;  // 4 exponent bytes (all >= 8)
    const uint32_t l = rk8_bitsel(e << 7, s, 0x80808080u);  // low bytes: exponent bit 0, mantissa
    const uint32_t h = rk8_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, exponent >> 1
    la = __byte_perm(l, h, 0x5140);
    lb = __byte_perm(l, h, 0x7362);
}

__global__ void __launch_bounds__(RW * KW * 32) kern(const __nv_bfloat16* __restrict__ W,
                                                                  const __nv_bfloat16* __restrict__ W2,
                                                                  const __nv_bfloat16* __restrict__ X,
                                                                  float* __restrict__ out, int M) {
    constexpr int SW = RK_S / (C * KW);  // k steps per warp
    static_assert(SW * C * KW == RK_S && SW >= 1, "k steps must split evenly");
    constexpr int ROWS = RW * MT * 16, TOK = NT * 8, THREADS = RW * KW * 32;
    constexpr int P = ROWS + 4, Q = (TOK * ROWS + C - 1) / C;
    const int tb = blockIdx.x, rt = blockIdx.y, ks = blockIdx.z;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int wr = warp % RW, wk = warp / RW;
    const int tok0 = tb * TOK;
    const int ntok = min(M - tok0, TOK);
    const int nel = ntok * ROWS;  // the same in every rank of the cluster
    const int s0 = (ks * KW + wk) * SW;
    const int tile0 = (rt * ROWS + wr * MT * 16) / 16;
    const uint32_t me = cluster_rank();
    // Shared memory: part[KW][TOK * P] (the kw warps' partials, rows fastest, padded), inbox[C][Q], mbarrier.
    extern __shared__ __align__(16) float rk_smem[];
    float (*part)[TOK * P] = (float (*)[TOK * P])rk_smem;
    float* inbox = rk_smem + KW * TOK * P;
    uint64_t* bar = (uint64_t*)(inbox + ((C * Q + 1) & ~1));
    if (RED == 1 && threadIdx.x == 0) {
        // This rank owns elements me, me + C, ...: C senders store 4 bytes per owned element.
        const int mine = nel > (int)me ? (nel - (int)me + C - 1) / C : 0;
        mbar_init(bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        mbar_expect_tx(bar, (uint32_t)(mine * C * 4));
    }
    if (RED == 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");  // publishes the mbarrier
    else asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    uint4 a[SW][MT][2], l8[SW][MT], b[SW][NT];
#pragma unroll
    for (int s = 0; s < SW; s++)
#pragma unroll
        for (int i = 0; i < MT; i++) {  // unit: 1024 bytes of hi' fragments, then 512 lo bytes
            const uint8_t* unit = reinterpret_cast<const uint8_t*>(W) + ((size_t)(tile0 + i) * RK_S + s0 + s) * 1536;
            a[s][i][0] = ld_stream(unit + lane * 16);
            a[s][i][1] = ld_stream(unit + 512 + lane * 16);
            l8[s][i] = ld_stream(unit + 1024 + lane * 16);
        }
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = j * 8 + g;
        const __nv_bfloat16* xp = X + (size_t)(tok0 + tok) * RK_K + s0 * 32 + 8 * t;
#pragma unroll
        for (int s = 0; s < SW; s++) b[s][j] = tok < ntok ? ld_x(xp + s * 32) : make_uint4(0, 0, 0, 0);
    }
    uint4 a2[SW][MT][2];  // the lo fragments, decoded from the lo bytes and the hi' exponents
#pragma unroll
    for (int s = 0; s < SW; s++)
#pragma unroll
        for (int i = 0; i < MT; i++) {
            rk8_lo(l8[s][i].x, a[s][i][0].x, a[s][i][0].y, a2[s][i][0].x, a2[s][i][0].y);
            rk8_lo(l8[s][i].y, a[s][i][0].z, a[s][i][0].w, a2[s][i][0].z, a2[s][i][0].w);
            rk8_lo(l8[s][i].z, a[s][i][1].x, a[s][i][1].y, a2[s][i][1].x, a2[s][i][1].y);
            rk8_lo(l8[s][i].w, a[s][i][1].z, a[s][i][1].w, a2[s][i][1].z, a2[s][i][1].w);
        }
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.f;
#pragma unroll
    for (int s = 0; s < SW; s++)
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const uint4 lo = a[s][i][0], hi = a[s][i][1], x = b[s][j];
                const uint4 lo2 = a2[s][i][0], hi2 = a2[s][i][1];
                mma(acc[i][j], lo.x, hi.x, lo.y, hi.y, x.x, x.y);
                mma(acc[i][j], lo.z, hi.z, lo.w, hi.w, x.z, x.w);
                mma(acc[i][j], lo2.x, hi2.x, lo2.y, hi2.y, x.x, x.y);
                mma(acc[i][j], lo2.z, hi2.z, lo2.w, hi2.w, x.z, x.w);
            }

#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const int lrow = wr * MT * 16 + i * 16 + g + (r >= 2 ? 8 : 0), tok = j * 8 + 2 * t + (r & 1);
                part[wk][tok * P + lrow] = acc[i][j][r];
            }
    __syncthreads();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every rank started (and its mbarrier is set)
    for (int e = threadIdx.x; e < nel; e += THREADS) {
        const int idx = (e / ROWS) * P + e % ROWS;
        float v = part[0][idx];
#pragma unroll
        for (int q = 1; q < KW; q++) v += part[q][idx];
        uint32_t remote;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote)
                     : "r"(smem_u32(inbox + me * Q + e / C)), "r"((uint32_t)(e % C)));
        if (RED == 1) {
            uint32_t rbar;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(smem_u32(bar)), "r"((uint32_t)(e % C)));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                         :: "r"(remote), "f"(v), "r"(rbar) : "memory");
        } else {
            asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote), "f"(v) : "memory");
        }
    }
    if (RED == 1) mbar_wait(bar, 0);  // every sender's bytes have landed here
    else cluster_sync();
    for (int k = threadIdx.x; k * C + (int)me < nel; k += THREADS) {
        const int e = k * C + me;
        float v = inbox[k];
#pragma unroll
        for (int q = 1; q < C; q++) v += inbox[q * Q + k];
        out[(size_t)(tok0 + e / ROWS) * RK_N + rt * ROWS + e % ROWS] = v;
    }
}


// host launcher (from RK8_LAUNCH: grid (token tiles, 256 / rows per CTA, C), cluster (1, 1, C))
void run(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 16 && x.size(1) == RK_K && w.numel() == (int64_t)RK_N * RK_K * 3 && w.scalar_type() == at::kByte &&
                x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kFloat && w.is_contiguous() &&
                x.is_contiguous() && out.is_contiguous(), "router_m16: operands");
    constexpr int Q_ = (NT * 8 * RW * MT * 16 + C - 1) / C;
    constexpr int smem = (KW * NT * 8 * (RW * MT * 16 + 4) + ((C * Q_ + 1) & ~1)) * 4 + 16;
    static bool attr_ = false;
    if (!attr_) {
        if (C > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        if (smem > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_ = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((M + NT * 8 - 1) / (NT * 8), 256 / (RW * MT * 16), C);
    cfg.blockDim = dim3(RW * KW * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = C;
    cfg.attrs = attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)w.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),
                                      (const __nv_bfloat16*)x.data_ptr(), (float*)out.data_ptr(), M));
}

}  // namespace c_router_m16

// ===== case router_m32: proj_rz<16, 1, 10, 1, 1, 1, 2, 0> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_router_m32 {
constexpr int N = 16;
constexpr int WG = 1;
constexpr int S = 10;
constexpr int CT = 1;
constexpr int CN = 1;
constexpr int KC = 1;
constexpr int HL = 2;
constexpr int RZL = 0;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void wgmma_n8(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n16(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %10, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n256(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %130, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "l"(da), "l"(db), "r"(scale_d));
}
template <int N> __device__ __forceinline__ void wgmma_t(float* d, uint64_t da, uint64_t db, int scale_d);
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wgmma_t<8>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n8(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<16>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n16(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<32>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n32(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<64>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n64(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<128>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n128(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<256>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n256(d, da, db, scale_d); }
// ---- router engine ("rz"): see dev/rz_patch.py. FP32 router weights as a BF16 hi + lo pair, A = W rows (the hi and
// lo boxes), B = x tokens, FP32 accumulation. Grid (token tiles, row tiles of 64 WG, k splits), cluster (CT, CN, 1):
// the CT CTAs of a cluster along tokens share each W stage (each bulk-copies 1 / CT of it and multicasts), the CN
// CTAs along rows share each x tile (N / CN tokens each). W packed [64-row tile][k tile][hi, lo][8 KB swizzled box]:
// one stage (KC k tiles) of a 64-row tile is one contiguous block. Uneven k ranges over the split. split > 1: the
// partials are summed in L2 with red.global.add.v4.f32 into out, which the CTAs zero first: the producer
// warpgroup's warps 1-3 zero this CTA's share, count in on cnt[0], wait until every CTA has, count out on cnt[1]
// (the last CTA resets both for the next call) and release the consumers' adds through a named barrier.
#ifdef RZ_NO_SYNC  // ablation: no zeroing / counting (wrong sums: timing only)
#define RZ_SYNC_OFF 1
#else
#define RZ_SYNC_OFF 0
#endif
struct RzShape {
    static constexpr int ROWS = 64 * WG;
    static constexpr int WBOX = HL * 8192;                   // one 64-row k tile: hi + lo (router) or the BF16 box
    static constexpr int WSTAGE = KC * WBOX;                 // one 64-row tile's stage
    static constexpr int X_BYTES = N * 128;                  // one k tile of x
    static constexpr int STAGE = WG * WSTAGE + KC * X_BYTES;
    static constexpr int P = ROWS + 4;                       // staged partial pitch (floats): conflict-free
    static constexpr int PART = N * P * 4;
    static constexpr int BASE = S * STAGE > PART ? S * STAGE : PART;
    static constexpr int SMEM = BASE + 2 * S * 8;
};
__device__ __forceinline__ uint32_t rz_ctaid_x() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t rz_ctaid_y() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctaid.y;" : "=r"(r)); return r; }
__device__ __forceinline__ void rz_tma_mc(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint16_t mask) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                 " [%0], [%1, {%2, %3}], [%4], %5;"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)), "h"(mask) : "memory");
}
__device__ __forceinline__ void rz_bulk(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void rz_arrive_rank(uint64_t* b, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(b)), "r"(rank));
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
}
__device__ __forceinline__ void rz_red4(float* g, float4 v) {
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(g), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ int rz_ld_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// HL = 2: the router (hi + lo boxes, FP32 out, zeroed + red.add). HL = 1: BF16 weights (pack_bk boxes), BF16 out:
// split 1 stores directly; split > 1 adds FP32 partials into the zero workspace ws ([M][Nout]); the last CTA of a
// tile (tile counter tcnt) converts the tile to BF16, re-zeroes it and resets the counter (ws stays all zero).
__global__ void __launch_bounds__(128 * (WG + 1), 1) kern(
        const uint8_t* __restrict__ wpk, const __grid_constant__ CUtensorMap tx, void* __restrict__ outp, int M,
        int Nout, int K, int* __restrict__ cnt, int D, float* __restrict__ ws, int* __restrict__ tcnt) {
    using G = RzShape;
    constexpr int GRP = CT * CN, XR = N / CN;
    static_assert(XR % 8 == 0 && (G::WBOX / CT) % 16 == 0, "multicast slices: whole x swizzle atoms, 16-byte W slices");
    float* __restrict__ out = (float*)outp;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint64_t* full = (uint64_t*)(smem + G::BASE);
    uint64_t* empty = full + S;

    const int tb = blockIdx.x, rt = blockIdx.y, ks = blockIdx.z, split = gridDim.z;
    // k split in whole stages (KC k tiles), uneven: no partial stage, so no divergent path around the WGMMAs (which
    // makes ptxas serialize them, C7520)
    const int KT = K / 64, KTC = KT / KC, kt0 = ks * KTC / split * KC, nst = (ks + 1) * KTC / split - ks * KTC / split;
    const int wgi = threadIdx.x / 128;                       // 0: producer, 1..WG: consumers
    const int nblk = gridDim.x * gridDim.y * gridDim.z;
    // Cluster coordinates: x = token tiles (W shared), y = row tiles (x shared); rank = x + y CT.
    const int xl = CT > 1 ? (int)rz_ctaid_x() : 0, yl = CN > 1 ? (int)rz_ctaid_y() : 0;
    uint16_t mask_w = 0, mask_x = 0;
#pragma unroll
    for (int i = 0; i < CT; i++) mask_w |= (uint16_t)(1u << (i + yl * CT));
#pragma unroll
    for (int j = 0; j < CN; j++) mask_x |= (uint16_t)(1u << (xl + j * CT));
    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < S; s++) { mbar_init(full + s, 1); mbar_init(empty + s, WG * GRP); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    // Every CTA's barriers are initialized before any multicast or remote arrive.
    if constexpr (GRP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n barrier.cluster.wait.acquire.aligned;" ::: "memory");

    if (wgi == 0) {
        if (threadIdx.x == 0) {
            for (int i = 0; i < nst; i++) {
                const int s = i % S;
                if (i >= S) mbar_wait(empty + s, ((i / S) - 1) & 1);
                if (D > 0 && i >= D) mbar_wait(full + (i - D) % S, ((i - D) / S) & 1);  // at most D stages in flight
                constexpr int kts = KC;
                const int kt = kt0 + i * KC;
                uint8_t* st = smem + s * G::STAGE;
                mbar_expect_tx(full + s, (uint32_t)G::STAGE);
#pragma unroll
                for (int c = 0; c < WG; c++) {
                    const uint8_t* src = wpk + ((size_t)(rt * WG + c) * KT + kt) * G::WBOX;
                    {
                        rz_bulk(st + c * G::WSTAGE, src, (uint32_t)kts * G::WBOX, full + s);
                    }
                }
                uint8_t* xs = st + WG * G::WSTAGE;
                for (int kk = 0; kk < kts; kk++) {
                    if constexpr (CN > 1) rz_tma_mc(xs + kk * G::X_BYTES + yl * XR * 128, &tx, (kt + kk) * 64, tb * N + yl * XR, full + s, mask_x);
                    else tma_2d(xs + kk * G::X_BYTES, &tx, (kt + kk) * 64, tb * N, full + s);
                }
            }
        } else if (HL == 2 && split > 1 && threadIdx.x >= 32 && !RZ_SYNC_OFF) {
            // warps 1-3 (dev/patch_rz_tsync.py): split rank 0 zeroes this output tile and counts it zeroed; every rank
            // takes its call generation from the tile's arrival counter and releases its adds once the tile is zeroed
            // for this call. tcnt (per-bucket base, host side): [2 tile] arrivals (split per call), [2 tile + 1] zeroed.
            const int tid = threadIdx.x - 32;
            int* tc = tcnt + 2 * (blockIdx.y * gridDim.x + blockIdx.x);
            int gen = 0;
            if (tid == 0) gen = atomicAdd(tc, 1) / split;
            if (ks == 0) {
                const int ntok = min(M - tb * N, N);
                constexpr int Q4 = G::ROWS / 4;
                for (int e = tid; e < ntok * Q4; e += 96)
                    *(float4*)(out + (size_t)(tb * N + e / Q4) * Nout + rt * G::ROWS + 4 * (e % Q4)) = make_float4(0.f, 0.f, 0.f, 0.f);
                __threadfence();
                asm volatile("bar.sync 2, 96;" ::: "memory");
                if (tid == 0) atomicAdd(tc + 1, 1);
            }
            if (tid == 0) {
                while (rz_ld_acquire(tc + 1) <= gen) {}
            }
            if (threadIdx.x < 64) {
                __syncwarp();
                asm volatile("bar.arrive 3, %0;" :: "n"(32 + WG * 128) : "memory");
            }
        }
        return;
    }
    float acc[N / 2];  // defined by the first WGMMA (scale-d = 0): no ordinary instruction writes it
    const int c = WG == 1 ? 0 : wgi - 1;
    {
    for (int i = 0; i < nst; i++) {
        const int s = i % S;
        mbar_wait(full + s, (i / S) & 1);
        const uint8_t* st = smem + s * G::STAGE;
        fence_acc<N / 2>(acc);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int kk = 0; kk < KC; kk++) {
            const uint64_t da = gmma_desc(st + c * G::WSTAGE + kk * G::WBOX);
            const uint64_t db = gmma_desc(st + WG * G::WSTAGE + kk * G::X_BYTES);
#pragma unroll
            for (int k = 0; k < 4; k++) {  // 64 = 4 x k16; +32 bytes per k16 inside the swizzled rows
                wgmma_t<N>(acc, da + 2 * k, db + 2 * k, (i > 0 || kk > 0 || k > 0) ? 1 : 0);
                if constexpr (HL == 2) wgmma_t<N>(acc, da + (8192 >> 4) + 2 * k, db + 2 * k, 1);
            }
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        fence_acc<N / 2>(acc);
        // Keep this stage's WGMMAs in flight; the previous stage's are complete: release its slot in every CTA that
        // multicasts into it (the whole cluster), unless no later load reuses it.
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        fence_acc<N / 2>(acc);
        if (i > 0 && i - 1 + S < nst && threadIdx.x % 128 == 0) {
            uint64_t* e = empty + (i - 1) % S;
            if constexpr (GRP == 1) mbar_arrive(e);
            else {
#pragma unroll
                for (int r = 0; r < GRP; r++) rz_arrive_rank(e, r);
            }
        }
    }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    fence_acc<N / 2>(acc);
    // Stage the tile as [N tokens][ROWS + 4] fp32 on the (now idle) ring, then add / store 16-byte row runs.
    asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");  // every consumer's WGMMAs retired: the ring is free
    float* part = (float*)smem;
    const int t = threadIdx.x % 128, w = t / 32, l = t % 32;
    {
        // acc[4j + q]: W row 16w + l/4 (+8 for q >= 2) of this warpgroup's 64, token 8j + 2 (l % 4) + (q & 1)
        const int row_l = c * 64 + 16 * w + l / 4;
#pragma unroll
        for (int j = 0; j < N / 8; j++)
#pragma unroll
            for (int q = 0; q < 4; q++)
                part[(8 * j + 2 * (l % 4) + (q & 1)) * G::P + row_l + (q >= 2 ? 8 : 0)] = acc[4 * j + q];
    }
    asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");
    if (HL == 2 && split > 1 && !RZ_SYNC_OFF) asm volatile("bar.sync 3, %0;" :: "n"(32 + WG * 128) : "memory");  // every CTA's zeroing is seen
    const int ntok = min(M - tb * N, N);
    constexpr int Q = G::ROWS / 4;
    if constexpr (HL == 2) {
        for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
            const int tok = e / Q, r = 4 * (e % Q);
            const float4 v = *(const float4*)(part + tok * G::P + r);
            float* g = out + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r;
#ifndef RZ_NO_RED
            if (split > 1) rz_red4(g, v);
            else *(float4*)g = v;
#endif
        }
    } else if (split == 1) {
        __nv_bfloat16* ob = (__nv_bfloat16*)outp;
        for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
            const int tok = e / Q, r = 4 * (e % Q);
            const float4 v = *(const float4*)(part + tok * G::P + r);
            const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
            uint2 u;
            u.x = *(const uint32_t*)&a;
            u.y = *(const uint32_t*)&b;
            *(uint2*)(ob + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r) = u;
        }
    } else {
        // add the partial into ws; the last CTA of the tile converts it to BF16 and leaves ws zero
        __shared__ int rz_last;
        for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
            const int tok = e / Q, r = 4 * (e % Q);
            rz_red4(ws + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r, *(const float4*)(part + tok * G::P + r));
        }
        __threadfence();
        asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");
        const int tile = tb * gridDim.y + rt;
        if (threadIdx.x == 128) rz_last = atomicAdd(tcnt + tile, 1) == split - 1;
        asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");
        if (rz_last) {
            __threadfence();
            __nv_bfloat16* ob = (__nv_bfloat16*)outp;
            for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
                const int tok = e / Q, r = 4 * (e % Q);
                float* g = ws + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r;
                const float4 v = __ldcg((const float4*)g);
                __stcg((float4*)g, make_float4(0.f, 0.f, 0.f, 0.f));
                const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
                uint2 u;
                u.x = *(const uint32_t*)&a;
                u.y = *(const uint32_t*)&b;
                *(uint2*)(ob + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r) = u;
            }
            if (threadIdx.x == 128) tcnt[tile] = 0;
        }
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}

// host launcher (from RZ_LAUNCH: grid (token tiles, N / (64 WG), split), split-K red.add into the output,
// self-resetting grid / tile counters; split 13, d 0)
void run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, torch::Tensor ws, torch::Tensor tcnt) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 256, K = 8192, split = 13, d = 0;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 32 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                out.is_contiguous() && out.scalar_type() == at::kFloat, "router_m32: operands");
    using G_ = RzShape;
    static int cap_ = 0;
    cudaLaunchConfig_t cfg = {};
    const int tt = (int)(((M + N - 1) / N + CT - 1) / CT * CT);
    cfg.gridDim = dim3(tt, (unsigned)(Nout / (64 * WG)), (unsigned)split);
    cfg.blockDim = dim3(128 * (WG + 1));
    cfg.dynamicSmemBytes = G_::SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CT; attr[0].val.clusterDim.y = CN; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = CT * CN > 1 ? 1 : 0;
    if (!cap_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, G_::SMEM));
        int per = 0, dev = 0, sms = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, 128 * (WG + 1), G_::SMEM));
        C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        cap_ = per * sms;
    }
    TORCH_CHECK(HL == 1 || split == 1 || (int64_t)tt * (Nout / (64 * WG)) * split <= cap_,
                "router_m32: the grid must be co-resident (", tt * (Nout / (64 * WG)) * split, " > ", cap_, ")");
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, N / CN);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), tx, out.data_ptr(), M, Nout, K,
                                      (int*)cnt.data_ptr(), d, (float*)ws.data_ptr(), (int*)tcnt.data_ptr()));
}

}  // namespace c_router_m32

// ===== case router_m128: proj_rz<32, 1, 5, 1, 1, 2, 2, 1> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_router_m128 {
constexpr int N = 32;
constexpr int WG = 1;
constexpr int S = 5;
constexpr int CT = 1;
constexpr int CN = 1;
constexpr int KC = 2;
constexpr int HL = 2;
constexpr int RZL = 1;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void wgmma_n8(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n16(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %10, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n256(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %130, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "l"(da), "l"(db), "r"(scale_d));
}
template <int N> __device__ __forceinline__ void wgmma_t(float* d, uint64_t da, uint64_t db, int scale_d);
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wgmma_t<8>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n8(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<16>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n16(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<32>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n32(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<64>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n64(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<128>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n128(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<256>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n256(d, da, db, scale_d); }
// ---- router engine ("rz"): see dev/rz_patch.py. FP32 router weights as a BF16 hi + lo pair, A = W rows (the hi and
// lo boxes), B = x tokens, FP32 accumulation. Grid (token tiles, row tiles of 64 WG, k splits), cluster (CT, CN, 1):
// the CT CTAs of a cluster along tokens share each W stage (each bulk-copies 1 / CT of it and multicasts), the CN
// CTAs along rows share each x tile (N / CN tokens each). W packed [64-row tile][k tile][hi, lo][8 KB swizzled box]:
// one stage (KC k tiles) of a 64-row tile is one contiguous block. Uneven k ranges over the split. split > 1: the
// partials are summed in L2 with red.global.add.v4.f32 into out, which the CTAs zero first: the producer
// warpgroup's warps 1-3 zero this CTA's share, count in on cnt[0], wait until every CTA has, count out on cnt[1]
// (the last CTA resets both for the next call) and release the consumers' adds through a named barrier.
#ifdef RZ_NO_SYNC  // ablation: no zeroing / counting (wrong sums: timing only)
#define RZ_SYNC_OFF 1
#else
#define RZ_SYNC_OFF 0
#endif
struct RzShape {
    static constexpr int ROWS = 64 * WG;
    static constexpr int WBOX = HL * 8192;                   // one 64-row k tile: hi + lo (router) or the BF16 box
    static constexpr int WSTAGE = KC * WBOX;                 // one 64-row tile's stage
    static constexpr int X_BYTES = N * 128;                  // one k tile of x
    static constexpr int STAGE = WG * WSTAGE + KC * X_BYTES;
    static constexpr int P = ROWS + 4;                       // staged partial pitch (floats): conflict-free
    static constexpr int PART = N * P * 4;
    static constexpr int BASE = S * STAGE > PART ? S * STAGE : PART;
    static constexpr int SMEM = BASE + 2 * S * 8;
};
__device__ __forceinline__ uint32_t rz_ctaid_x() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t rz_ctaid_y() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctaid.y;" : "=r"(r)); return r; }
__device__ __forceinline__ void rz_tma_mc(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint16_t mask) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                 " [%0], [%1, {%2, %3}], [%4], %5;"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)), "h"(mask) : "memory");
}
__device__ __forceinline__ void rz_bulk(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void rz_arrive_rank(uint64_t* b, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(b)), "r"(rank));
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
}
__device__ __forceinline__ void rz_red4(float* g, float4 v) {
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(g), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ int rz_ld_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// HL = 2: the router (hi + lo boxes, FP32 out, zeroed + red.add). HL = 1: BF16 weights (pack_bk boxes), BF16 out:
// split 1 stores directly; split > 1 adds FP32 partials into the zero workspace ws ([M][Nout]); the last CTA of a
// tile (tile counter tcnt) converts the tile to BF16, re-zeroes it and resets the counter (ws stays all zero).
__global__ void __launch_bounds__(128 * (WG + 1), 1) kern(
        const uint8_t* __restrict__ wpk, const __grid_constant__ CUtensorMap tx, void* __restrict__ outp, int M,
        int Nout, int K, int* __restrict__ cnt, int D, float* __restrict__ ws, int* __restrict__ tcnt) {
    using G = RzShape;
    constexpr int GRP = CT * CN, XR = N / CN;
    static_assert(XR % 8 == 0 && (G::WBOX / CT) % 16 == 0, "multicast slices: whole x swizzle atoms, 16-byte W slices");
    float* __restrict__ out = (float*)outp;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint64_t* full = (uint64_t*)(smem + G::BASE);
    uint64_t* empty = full + S;

    const int tb = blockIdx.x, rt = blockIdx.y, ks = blockIdx.z, split = gridDim.z;
    // k split in whole stages (KC k tiles), uneven: no partial stage, so no divergent path around the WGMMAs (which
    // makes ptxas serialize them, C7520)
    const int KT = K / 64, KTC = KT / KC, kt0 = ks * KTC / split * KC, nst = (ks + 1) * KTC / split - ks * KTC / split;
    const int wgi = threadIdx.x / 128;                       // 0: producer, 1..WG: consumers
    const int nblk = gridDim.x * gridDim.y * gridDim.z;
    // Cluster coordinates: x = token tiles (W shared), y = row tiles (x shared); rank = x + y CT.
    const int xl = CT > 1 ? (int)rz_ctaid_x() : 0, yl = CN > 1 ? (int)rz_ctaid_y() : 0;
    uint16_t mask_w = 0, mask_x = 0;
#pragma unroll
    for (int i = 0; i < CT; i++) mask_w |= (uint16_t)(1u << (i + yl * CT));
#pragma unroll
    for (int j = 0; j < CN; j++) mask_x |= (uint16_t)(1u << (xl + j * CT));
    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < S; s++) { mbar_init(full + s, 1); mbar_init(empty + s, WG * GRP); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    // Every CTA's barriers are initialized before any multicast or remote arrive.
    if constexpr (GRP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n barrier.cluster.wait.acquire.aligned;" ::: "memory");

    if (wgi == 0) {
        if (threadIdx.x == 0) {
            for (int i = 0; i < nst; i++) {
                const int s = i % S;
                if (i >= S) mbar_wait(empty + s, ((i / S) - 1) & 1);
                if (D > 0 && i >= D) mbar_wait(full + (i - D) % S, ((i - D) / S) & 1);  // at most D stages in flight
                constexpr int kts = KC;
                const int kt = kt0 + i * KC;
                uint8_t* st = smem + s * G::STAGE;
                mbar_expect_tx(full + s, (uint32_t)G::STAGE);
#pragma unroll
                for (int c = 0; c < WG; c++) {
                    const uint8_t* src = wpk + ((size_t)(rt * WG + c) * KT + kt) * G::WBOX;
                    {
                        rz_bulk(st + c * G::WSTAGE, src, (uint32_t)kts * G::WBOX, full + s);
                    }
                }
                uint8_t* xs = st + WG * G::WSTAGE;
                for (int kk = 0; kk < kts; kk++) {
                    if constexpr (CN > 1) rz_tma_mc(xs + kk * G::X_BYTES + yl * XR * 128, &tx, (kt + kk) * 64, tb * N + yl * XR, full + s, mask_x);
                    else tma_2d(xs + kk * G::X_BYTES, &tx, (kt + kk) * 64, tb * N, full + s);
                }
            }
        } else if (HL == 2 && split > 1 && threadIdx.x >= 32 && !RZ_SYNC_OFF) {
            // warps 1-3 (dev/patch_rz_tsync.py): split rank 0 zeroes this output tile and counts it zeroed; every rank
            // takes its call generation from the tile's arrival counter and releases its adds once the tile is zeroed
            // for this call. tcnt (per-bucket base, host side): [2 tile] arrivals (split per call), [2 tile + 1] zeroed.
            const int tid = threadIdx.x - 32;
            int* tc = tcnt + 2 * (blockIdx.y * gridDim.x + blockIdx.x);
            int gen = 0;
            if (tid == 0) gen = atomicAdd(tc, 1) / split;
            if (ks == 0) {
                const int ntok = min(M - tb * N, N);
                constexpr int Q4 = G::ROWS / 4;
                for (int e = tid; e < ntok * Q4; e += 96)
                    *(float4*)(out + (size_t)(tb * N + e / Q4) * Nout + rt * G::ROWS + 4 * (e % Q4)) = make_float4(0.f, 0.f, 0.f, 0.f);
                __threadfence();
                asm volatile("bar.sync 2, 96;" ::: "memory");
                if (tid == 0) atomicAdd(tc + 1, 1);
            }
            if (tid == 0) {
                while (rz_ld_acquire(tc + 1) <= gen) {}
            }
            if (threadIdx.x < 64) {
                __syncwarp();
                asm volatile("bar.arrive 3, %0;" :: "n"(32 + WG * 128) : "memory");
            }
        }
        return;
    }
    float acc[N / 2];  // defined by the first WGMMA (scale-d = 0): no ordinary instruction writes it
    const int c = WG == 1 ? 0 : wgi - 1;
    {
    // lean loop (dev/patch_rz_lean.py): slot / phase / previous slot as counters, 32-bit descriptor low words
    const uint32_t a_full = smem_u32(full);
    const uint32_t d0 = (uint32_t)gmma_desc(smem);  // low word of shared offset 0; high word 0x40000040
    int s = 0, ph = 0, sprev = 0;
    for (int i = 0; i < nst; i++) {
        asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                     :: "r"(a_full + 8u * (uint32_t)s), "r"((uint32_t)ph) : "memory");
        const uint32_t dst = d0 + (((uint32_t)s * (uint32_t)G::STAGE) >> 4);
        fence_acc<N / 2>(acc);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int kk = 0; kk < KC; kk++) {
            const uint32_t da = dst + (uint32_t)((c * G::WSTAGE + kk * G::WBOX) >> 4);
            const uint32_t db = dst + (uint32_t)((WG * G::WSTAGE + kk * G::X_BYTES) >> 4);
#pragma unroll
            for (int k = 0; k < 4; k++) {  // 64 = 4 x k16; +32 bytes per k16 inside the swizzled rows
                wgmma_t<N>(acc, ((uint64_t)0x40000040u << 32) | (uint64_t)(da + 2u * k),
                           ((uint64_t)0x40000040u << 32) | (uint64_t)(db + 2u * k), (i > 0 || kk > 0 || k > 0) ? 1 : 0);
                if constexpr (HL == 2)
                    wgmma_t<N>(acc, ((uint64_t)0x40000040u << 32) | (uint64_t)(da + (8192u >> 4) + 2u * k),
                               ((uint64_t)0x40000040u << 32) | (uint64_t)(db + 2u * k), 1);
            }
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        fence_acc<N / 2>(acc);
        // Keep this stage's WGMMAs in flight; the previous stage's are complete: release its slot in every CTA that
        // multicasts into it (the whole cluster), unless no later load reuses it.
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        fence_acc<N / 2>(acc);
        if (i > 0 && i - 1 + S < nst && threadIdx.x % 128 == 0) {
            uint64_t* e = empty + sprev;
            if constexpr (GRP == 1) mbar_arrive(e);
            else {
#pragma unroll
                for (int r = 0; r < GRP; r++) rz_arrive_rank(e, r);
            }
        }
        sprev = s;
        if (++s == S) { s = 0; ph ^= 1; }
    }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    fence_acc<N / 2>(acc);
    // Stage the tile as [N tokens][ROWS + 4] fp32 on the (now idle) ring, then add / store 16-byte row runs.
    asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");  // every consumer's WGMMAs retired: the ring is free
    float* part = (float*)smem;
    const int t = threadIdx.x % 128, w = t / 32, l = t % 32;
    {
        // acc[4j + q]: W row 16w + l/4 (+8 for q >= 2) of this warpgroup's 64, token 8j + 2 (l % 4) + (q & 1)
        const int row_l = c * 64 + 16 * w + l / 4;
#pragma unroll
        for (int j = 0; j < N / 8; j++)
#pragma unroll
            for (int q = 0; q < 4; q++)
                part[(8 * j + 2 * (l % 4) + (q & 1)) * G::P + row_l + (q >= 2 ? 8 : 0)] = acc[4 * j + q];
    }
    asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");
    if (HL == 2 && split > 1 && !RZ_SYNC_OFF) asm volatile("bar.sync 3, %0;" :: "n"(32 + WG * 128) : "memory");  // every CTA's zeroing is seen
    const int ntok = min(M - tb * N, N);
    constexpr int Q = G::ROWS / 4;
    if constexpr (HL == 2) {
        for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
            const int tok = e / Q, r = 4 * (e % Q);
            const float4 v = *(const float4*)(part + tok * G::P + r);
            float* g = out + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r;
#ifndef RZ_NO_RED
            if (split > 1) rz_red4(g, v);
            else *(float4*)g = v;
#endif
        }
    } else if (split == 1) {
        __nv_bfloat16* ob = (__nv_bfloat16*)outp;
        for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
            const int tok = e / Q, r = 4 * (e % Q);
            const float4 v = *(const float4*)(part + tok * G::P + r);
            const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
            uint2 u;
            u.x = *(const uint32_t*)&a;
            u.y = *(const uint32_t*)&b;
            *(uint2*)(ob + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r) = u;
        }
    } else {
        // add the partial into ws; the last CTA of the tile converts it to BF16 and leaves ws zero
        __shared__ int rz_last;
        for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
            const int tok = e / Q, r = 4 * (e % Q);
            rz_red4(ws + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r, *(const float4*)(part + tok * G::P + r));
        }
        __threadfence();
        asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");
        const int tile = tb * gridDim.y + rt;
        if (threadIdx.x == 128) rz_last = atomicAdd(tcnt + tile, 1) == split - 1;
        asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");
        if (rz_last) {
            __threadfence();
            __nv_bfloat16* ob = (__nv_bfloat16*)outp;
            for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
                const int tok = e / Q, r = 4 * (e % Q);
                float* g = ws + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r;
                const float4 v = __ldcg((const float4*)g);
                __stcg((float4*)g, make_float4(0.f, 0.f, 0.f, 0.f));
                const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
                uint2 u;
                u.x = *(const uint32_t*)&a;
                u.y = *(const uint32_t*)&b;
                *(uint2*)(ob + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r) = u;
            }
            if (threadIdx.x == 128) tcnt[tile] = 0;
        }
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}

// host launcher (from RZ_LAUNCH: grid (token tiles, N / (64 WG), split), split-K red.add into the output,
// self-resetting grid / tile counters; split 8, d 3)
void run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, torch::Tensor ws, torch::Tensor tcnt) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 256, K = 8192, split = 8, d = 3;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 128 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                out.is_contiguous() && out.scalar_type() == at::kFloat, "router_m128: operands");
    using G_ = RzShape;
    static int cap_ = 0;
    cudaLaunchConfig_t cfg = {};
    const int tt = (int)(((M + N - 1) / N + CT - 1) / CT * CT);
    cfg.gridDim = dim3(tt, (unsigned)(Nout / (64 * WG)), (unsigned)split);
    cfg.blockDim = dim3(128 * (WG + 1));
    cfg.dynamicSmemBytes = G_::SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CT; attr[0].val.clusterDim.y = CN; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = CT * CN > 1 ? 1 : 0;
    if (!cap_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, G_::SMEM));
        int per = 0, dev = 0, sms = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, 128 * (WG + 1), G_::SMEM));
        C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        cap_ = per * sms;
    }
    TORCH_CHECK(HL == 1 || split == 1 || (int64_t)tt * (Nout / (64 * WG)) * split <= cap_,
                "router_m128: the grid must be co-resident (", tt * (Nout / (64 * WG)) * split, " > ", cap_, ")");
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, N / CN);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), tx, out.data_ptr(), M, Nout, K,
                                      (int*)cnt.data_ptr(), d, (float*)ws.data_ptr(), (int*)tcnt.data_ptr()));
}

}  // namespace c_router_m128

// ===== case router_m256: proj_rz<64, 1, 8, 1, 1, 1, 2, 1> as a hard-coded kernel (dev/percase/gen_percase.py)
namespace c_router_m256 {
constexpr int N = 64;
constexpr int WG = 1;
constexpr int S = 8;
constexpr int CT = 1;
constexpr int CN = 1;
constexpr int KC = 1;
constexpr int HL = 2;
constexpr int RZL = 1;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void wgmma_n8(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n16(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %10, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_n256(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %130, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "l"(da), "l"(db), "r"(scale_d));
}
template <int N> __device__ __forceinline__ void wgmma_t(float* d, uint64_t da, uint64_t db, int scale_d);
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wgmma_t<8>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n8(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<16>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n16(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<32>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n32(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<64>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n64(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<128>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n128(d, da, db, scale_d); }
template <> __device__ __forceinline__ void wgmma_t<256>(float* d, uint64_t da, uint64_t db, int scale_d) { wgmma_n256(d, da, db, scale_d); }
// ---- router engine ("rz"): see dev/rz_patch.py. FP32 router weights as a BF16 hi + lo pair, A = W rows (the hi and
// lo boxes), B = x tokens, FP32 accumulation. Grid (token tiles, row tiles of 64 WG, k splits), cluster (CT, CN, 1):
// the CT CTAs of a cluster along tokens share each W stage (each bulk-copies 1 / CT of it and multicasts), the CN
// CTAs along rows share each x tile (N / CN tokens each). W packed [64-row tile][k tile][hi, lo][8 KB swizzled box]:
// one stage (KC k tiles) of a 64-row tile is one contiguous block. Uneven k ranges over the split. split > 1: the
// partials are summed in L2 with red.global.add.v4.f32 into out, which the CTAs zero first: the producer
// warpgroup's warps 1-3 zero this CTA's share, count in on cnt[0], wait until every CTA has, count out on cnt[1]
// (the last CTA resets both for the next call) and release the consumers' adds through a named barrier.
#ifdef RZ_NO_SYNC  // ablation: no zeroing / counting (wrong sums: timing only)
#define RZ_SYNC_OFF 1
#else
#define RZ_SYNC_OFF 0
#endif
struct RzShape {
    static constexpr int ROWS = 64 * WG;
    static constexpr int WBOX = HL * 8192;                   // one 64-row k tile: hi + lo (router) or the BF16 box
    static constexpr int WSTAGE = KC * WBOX;                 // one 64-row tile's stage
    static constexpr int X_BYTES = N * 128;                  // one k tile of x
    static constexpr int STAGE = WG * WSTAGE + KC * X_BYTES;
    static constexpr int P = ROWS + 4;                       // staged partial pitch (floats): conflict-free
    static constexpr int PART = N * P * 4;
    static constexpr int BASE = S * STAGE > PART ? S * STAGE : PART;
    static constexpr int SMEM = BASE + 2 * S * 8;
};
__device__ __forceinline__ uint32_t rz_ctaid_x() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t rz_ctaid_y() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctaid.y;" : "=r"(r)); return r; }
__device__ __forceinline__ void rz_tma_mc(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint16_t mask) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                 " [%0], [%1, {%2, %3}], [%4], %5;"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)), "h"(mask) : "memory");
}
__device__ __forceinline__ void rz_bulk(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void rz_arrive_rank(uint64_t* b, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(b)), "r"(rank));
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
}
__device__ __forceinline__ void rz_red4(float* g, float4 v) {
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(g), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ int rz_ld_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// HL = 2: the router (hi + lo boxes, FP32 out, zeroed + red.add). HL = 1: BF16 weights (pack_bk boxes), BF16 out:
// split 1 stores directly; split > 1 adds FP32 partials into the zero workspace ws ([M][Nout]); the last CTA of a
// tile (tile counter tcnt) converts the tile to BF16, re-zeroes it and resets the counter (ws stays all zero).
__global__ void __launch_bounds__(128 * (WG + 1), 1) kern(
        const uint8_t* __restrict__ wpk, const __grid_constant__ CUtensorMap tx, void* __restrict__ outp, int M,
        int Nout, int K, int* __restrict__ cnt, int D, float* __restrict__ ws, int* __restrict__ tcnt) {
    using G = RzShape;
    constexpr int GRP = CT * CN, XR = N / CN;
    static_assert(XR % 8 == 0 && (G::WBOX / CT) % 16 == 0, "multicast slices: whole x swizzle atoms, 16-byte W slices");
    float* __restrict__ out = (float*)outp;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint64_t* full = (uint64_t*)(smem + G::BASE);
    uint64_t* empty = full + S;

    const int tb = blockIdx.x, rt = blockIdx.y, ks = blockIdx.z, split = gridDim.z;
    // k split in whole stages (KC k tiles), uneven: no partial stage, so no divergent path around the WGMMAs (which
    // makes ptxas serialize them, C7520)
    const int KT = K / 64, KTC = KT / KC, kt0 = ks * KTC / split * KC, nst = (ks + 1) * KTC / split - ks * KTC / split;
    const int wgi = threadIdx.x / 128;                       // 0: producer, 1..WG: consumers
    const int nblk = gridDim.x * gridDim.y * gridDim.z;
    // Cluster coordinates: x = token tiles (W shared), y = row tiles (x shared); rank = x + y CT.
    const int xl = CT > 1 ? (int)rz_ctaid_x() : 0, yl = CN > 1 ? (int)rz_ctaid_y() : 0;
    uint16_t mask_w = 0, mask_x = 0;
#pragma unroll
    for (int i = 0; i < CT; i++) mask_w |= (uint16_t)(1u << (i + yl * CT));
#pragma unroll
    for (int j = 0; j < CN; j++) mask_x |= (uint16_t)(1u << (xl + j * CT));
    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < S; s++) { mbar_init(full + s, 1); mbar_init(empty + s, WG * GRP); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    // Every CTA's barriers are initialized before any multicast or remote arrive.
    if constexpr (GRP > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n barrier.cluster.wait.acquire.aligned;" ::: "memory");

    if (wgi == 0) {
        if (threadIdx.x == 0) {
            for (int i = 0; i < nst; i++) {
                const int s = i % S;
                if (i >= S) mbar_wait(empty + s, ((i / S) - 1) & 1);
                if (D > 0 && i >= D) mbar_wait(full + (i - D) % S, ((i - D) / S) & 1);  // at most D stages in flight
                constexpr int kts = KC;
                const int kt = kt0 + i * KC;
                uint8_t* st = smem + s * G::STAGE;
                mbar_expect_tx(full + s, (uint32_t)G::STAGE);
#pragma unroll
                for (int c = 0; c < WG; c++) {
                    const uint8_t* src = wpk + ((size_t)(rt * WG + c) * KT + kt) * G::WBOX;
                    {
                        rz_bulk(st + c * G::WSTAGE, src, (uint32_t)kts * G::WBOX, full + s);
                    }
                }
                uint8_t* xs = st + WG * G::WSTAGE;
                for (int kk = 0; kk < kts; kk++) {
                    if constexpr (CN > 1) rz_tma_mc(xs + kk * G::X_BYTES + yl * XR * 128, &tx, (kt + kk) * 64, tb * N + yl * XR, full + s, mask_x);
                    else tma_2d(xs + kk * G::X_BYTES, &tx, (kt + kk) * 64, tb * N, full + s);
                }
            }
        } else if (HL == 2 && split > 1 && threadIdx.x >= 32 && !RZ_SYNC_OFF) {
            // warps 1-3 (dev/patch_rz_tsync.py): split rank 0 zeroes this output tile and counts it zeroed; every rank
            // takes its call generation from the tile's arrival counter and releases its adds once the tile is zeroed
            // for this call. tcnt (per-bucket base, host side): [2 tile] arrivals (split per call), [2 tile + 1] zeroed.
            const int tid = threadIdx.x - 32;
            int* tc = tcnt + 2 * (blockIdx.y * gridDim.x + blockIdx.x);
            int gen = 0;
            if (tid == 0) gen = atomicAdd(tc, 1) / split;
            if (ks == 0) {
                const int ntok = min(M - tb * N, N);
                constexpr int Q4 = G::ROWS / 4;
                for (int e = tid; e < ntok * Q4; e += 96)
                    *(float4*)(out + (size_t)(tb * N + e / Q4) * Nout + rt * G::ROWS + 4 * (e % Q4)) = make_float4(0.f, 0.f, 0.f, 0.f);
                __threadfence();
                asm volatile("bar.sync 2, 96;" ::: "memory");
                if (tid == 0) atomicAdd(tc + 1, 1);
            }
            if (tid == 0) {
                while (rz_ld_acquire(tc + 1) <= gen) {}
            }
            if (threadIdx.x < 64) {
                __syncwarp();
                asm volatile("bar.arrive 3, %0;" :: "n"(32 + WG * 128) : "memory");
            }
        }
        return;
    }
    float acc[N / 2];  // defined by the first WGMMA (scale-d = 0): no ordinary instruction writes it
    const int c = WG == 1 ? 0 : wgi - 1;
    {
    // lean loop (dev/patch_rz_lean.py): slot / phase / previous slot as counters, 32-bit descriptor low words
    const uint32_t a_full = smem_u32(full);
    const uint32_t d0 = (uint32_t)gmma_desc(smem);  // low word of shared offset 0; high word 0x40000040
    int s = 0, ph = 0, sprev = 0;
    for (int i = 0; i < nst; i++) {
        asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                     :: "r"(a_full + 8u * (uint32_t)s), "r"((uint32_t)ph) : "memory");
        const uint32_t dst = d0 + (((uint32_t)s * (uint32_t)G::STAGE) >> 4);
        fence_acc<N / 2>(acc);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int kk = 0; kk < KC; kk++) {
            const uint32_t da = dst + (uint32_t)((c * G::WSTAGE + kk * G::WBOX) >> 4);
            const uint32_t db = dst + (uint32_t)((WG * G::WSTAGE + kk * G::X_BYTES) >> 4);
#pragma unroll
            for (int k = 0; k < 4; k++) {  // 64 = 4 x k16; +32 bytes per k16 inside the swizzled rows
                wgmma_t<N>(acc, ((uint64_t)0x40000040u << 32) | (uint64_t)(da + 2u * k),
                           ((uint64_t)0x40000040u << 32) | (uint64_t)(db + 2u * k), (i > 0 || kk > 0 || k > 0) ? 1 : 0);
                if constexpr (HL == 2)
                    wgmma_t<N>(acc, ((uint64_t)0x40000040u << 32) | (uint64_t)(da + (8192u >> 4) + 2u * k),
                               ((uint64_t)0x40000040u << 32) | (uint64_t)(db + 2u * k), 1);
            }
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        fence_acc<N / 2>(acc);
        // Keep this stage's WGMMAs in flight; the previous stage's are complete: release its slot in every CTA that
        // multicasts into it (the whole cluster), unless no later load reuses it.
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        fence_acc<N / 2>(acc);
        if (i > 0 && i - 1 + S < nst && threadIdx.x % 128 == 0) {
            uint64_t* e = empty + sprev;
            if constexpr (GRP == 1) mbar_arrive(e);
            else {
#pragma unroll
                for (int r = 0; r < GRP; r++) rz_arrive_rank(e, r);
            }
        }
        sprev = s;
        if (++s == S) { s = 0; ph ^= 1; }
    }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    fence_acc<N / 2>(acc);
    // Stage the tile as [N tokens][ROWS + 4] fp32 on the (now idle) ring, then add / store 16-byte row runs.
    asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");  // every consumer's WGMMAs retired: the ring is free
    float* part = (float*)smem;
    const int t = threadIdx.x % 128, w = t / 32, l = t % 32;
    {
        // acc[4j + q]: W row 16w + l/4 (+8 for q >= 2) of this warpgroup's 64, token 8j + 2 (l % 4) + (q & 1)
        const int row_l = c * 64 + 16 * w + l / 4;
#pragma unroll
        for (int j = 0; j < N / 8; j++)
#pragma unroll
            for (int q = 0; q < 4; q++)
                part[(8 * j + 2 * (l % 4) + (q & 1)) * G::P + row_l + (q >= 2 ? 8 : 0)] = acc[4 * j + q];
    }
    asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");
    if (HL == 2 && split > 1 && !RZ_SYNC_OFF) asm volatile("bar.sync 3, %0;" :: "n"(32 + WG * 128) : "memory");  // every CTA's zeroing is seen
    const int ntok = min(M - tb * N, N);
    constexpr int Q = G::ROWS / 4;
    if constexpr (HL == 2) {
        for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
            const int tok = e / Q, r = 4 * (e % Q);
            const float4 v = *(const float4*)(part + tok * G::P + r);
            float* g = out + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r;
#ifndef RZ_NO_RED
            if (split > 1) rz_red4(g, v);
            else *(float4*)g = v;
#endif
        }
    } else if (split == 1) {
        __nv_bfloat16* ob = (__nv_bfloat16*)outp;
        for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
            const int tok = e / Q, r = 4 * (e % Q);
            const float4 v = *(const float4*)(part + tok * G::P + r);
            const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
            uint2 u;
            u.x = *(const uint32_t*)&a;
            u.y = *(const uint32_t*)&b;
            *(uint2*)(ob + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r) = u;
        }
    } else {
        // add the partial into ws; the last CTA of the tile converts it to BF16 and leaves ws zero
        __shared__ int rz_last;
        for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
            const int tok = e / Q, r = 4 * (e % Q);
            rz_red4(ws + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r, *(const float4*)(part + tok * G::P + r));
        }
        __threadfence();
        asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");
        const int tile = tb * gridDim.y + rt;
        if (threadIdx.x == 128) rz_last = atomicAdd(tcnt + tile, 1) == split - 1;
        asm volatile("bar.sync 1, %0;" :: "n"(WG * 128) : "memory");
        if (rz_last) {
            __threadfence();
            __nv_bfloat16* ob = (__nv_bfloat16*)outp;
            for (int e = threadIdx.x - 128; e < ntok * Q; e += WG * 128) {
                const int tok = e / Q, r = 4 * (e % Q);
                float* g = ws + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r;
                const float4 v = __ldcg((const float4*)g);
                __stcg((float4*)g, make_float4(0.f, 0.f, 0.f, 0.f));
                const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
                uint2 u;
                u.x = *(const uint32_t*)&a;
                u.y = *(const uint32_t*)&b;
                *(uint2*)(ob + (size_t)(tb * N + tok) * Nout + rt * G::ROWS + r) = u;
            }
            if (threadIdx.x == 128) tcnt[tile] = 0;
        }
    }
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}

// host launcher (from RZ_LAUNCH: grid (token tiles, N / (64 WG), split), split-K red.add into the output,
// self-resetting grid / tile counters; split 8, d 6)
void run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, torch::Tensor ws, torch::Tensor tcnt) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    constexpr int Nout = 256, K = 8192, split = 8, d = 6;
    const int M = (int)x.size(0);
    TORCH_CHECK(M == 256 && x.size(1) == K && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
                out.is_contiguous() && out.scalar_type() == at::kFloat, "router_m256: operands");
    using G_ = RzShape;
    static int cap_ = 0;
    cudaLaunchConfig_t cfg = {};
    const int tt = (int)(((M + N - 1) / N + CT - 1) / CT * CT);
    cfg.gridDim = dim3(tt, (unsigned)(Nout / (64 * WG)), (unsigned)split);
    cfg.blockDim = dim3(128 * (WG + 1));
    cfg.dynamicSmemBytes = G_::SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CT; attr[0].val.clusterDim.y = CN; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = CT * CN > 1 ? 1 : 0;
    if (!cap_) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, G_::SMEM));
        int per = 0, dev = 0, sms = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, 128 * (WG + 1), G_::SMEM));
        C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        cap_ = per * sms;
    }
    TORCH_CHECK(HL == 1 || split == 1 || (int64_t)tt * (Nout / (64 * WG)) * split <= cap_,
                "router_m256: the grid must be co-resident (", tt * (Nout / (64 * WG)) * split, " > ", cap_, ")");
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, N / CN);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), tx, out.data_ptr(), M, Nout, K,
                                      (int*)cnt.data_ptr(), d, (float*)ws.data_ptr(), (int*)tcnt.data_ptr()));
}

}  // namespace c_router_m256

// ===== case o_m16: from _O16_SOURCE (own source; hard-coded below by hand)
// needs #include <torch/extension.h>
// needs #include <ATen/cuda/CUDAContext.h>
// needs #include <c10/cuda/CUDAException.h>
// needs #include <cuda_bf16.h>
// needs #include <cudaTypedefs.h>
// needs #include <cuda.h>
namespace c_o_m16 {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void wgmma_n16(float* d, uint64_t da, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %10, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(da), "l"(db), "r"(scale_d));
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}

static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}



constexpr int CHUNK = 2, DEPTH = 1;  // the table's (chunk, depth) for this case
__global__ __launch_bounds__(128) void kern(const uint8_t* wp, const __grid_constant__ CUtensorMap tx, __nv_bfloat16* out,int M) {
 extern __shared__ __align__(1024) uint8_t sm[];
 uint8_t* xs=sm+131072; uint8_t* os=sm+163840;
 uint64_t* bar=(uint64_t*)(sm+167936);
 if(threadIdx.x==0) {
  for(int i=0;i<16/CHUNK;i++) mbar_init(bar+i,1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 if(threadIdx.x==0) {
  for(int i=0;i<16/CHUNK;i++) {
   mbar_expect_tx(bar+i,CHUNK*(8192+2048));
   asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(smem_u32(sm+i*CHUNK*8192)),"l"(wp+(size_t)blockIdx.x*131072+i*CHUNK*8192),"r"(CHUNK*8192),"r"(smem_u32(bar+i)):"memory");
   for(int j=0;j<CHUNK;j++) tma_2d(xs+(i*CHUNK+j)*2048,&tx,(i*CHUNK+j)*64,0,bar+i);
  }
 }
 float acc[8]={0};
 asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
 #pragma unroll
 for(int i=0;i<16/CHUNK;i++) {
  mbar_wait(bar+i,0);
  #pragma unroll
  for(int j=0;j<CHUNK;j++) {
   int k=i*CHUNK+j;
   uint64_t da=gmma_desc(sm+k*8192), db=gmma_desc(xs+k*2048);
   #pragma unroll
   for(int q=0;q<4;q++) wgmma_n16(acc,da+q*2,db+q*2,1);
   asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
   asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(DEPTH):"memory");
  }
 }
 asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
 int warp=threadIdx.x/32,l=threadIdx.x%32;
 #pragma unroll
 for(int j=0;j<2;j++)
 #pragma unroll
 for(int q=0;q<4;q++) ((__nv_bfloat16*)os)[(8*j+2*(l%4)+(q&1))*72+16*warp+l/4+8*(q>>1)]=__float2bfloat16(acc[4*j+q]);
 __syncthreads();
 int t=threadIdx.x/8,ch=threadIdx.x%8;
 if(t<M) *(uint4*)(out+t*8192+blockIdx.x*64+ch*8)=*(uint4*)(os+t*144+ch*16);
}
void run(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  TORCH_CHECK(x.size(0) == 16 && x.size(1) == 1024 && x.is_contiguous() && out.is_contiguous(), "o_m16: operands");
  auto map = make_map(x.data_ptr(), x.size(0), 1024, 16);
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 169000);
  kern<<<128, 128, 169000, stream>>>((uint8_t*)w.data_ptr(), map, (__nv_bfloat16*)out.data_ptr(), x.size(0));
}

}  // namespace c_o_m16

// ===== case o_m32: from _O32_SOURCE (own source; hard-coded below by hand)
// needs #include <torch/extension.h>
// needs #include <ATen/cuda/CUDAContext.h>
// needs #include <c10/cuda/CUDAException.h>
// needs #include <cuda_bf16.h>
// needs #include <cudaTypedefs.h>
// needs #include <cuda.h>
namespace c_o_m32 {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void wgmma_n32(float* d,uint64_t da,uint64_t db,int sd){
 asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da),"l"(db),"r"(sd));
}
static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}

static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}



constexpr int CHUNK = 2, DEPTH = 1;  // the table's (chunk, depth) for this case
__global__ __launch_bounds__(128) void kern(const uint8_t* wp, const __grid_constant__ CUtensorMap tx, __nv_bfloat16* out,int M) {
 extern __shared__ __align__(1024) uint8_t sm[];
 uint8_t* xs=sm+131072; uint8_t* os=sm+196608;
 uint64_t* bar=(uint64_t*)(sm+204800);
 if(threadIdx.x==0) {
  for(int i=0;i<16/CHUNK;i++) mbar_init(bar+i,1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 if(threadIdx.x==0) {
  for(int i=0;i<16/CHUNK;i++) {
   mbar_expect_tx(bar+i,CHUNK*(8192+4096));
   asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(smem_u32(sm+i*CHUNK*8192)),"l"(wp+(size_t)blockIdx.x*131072+i*CHUNK*8192),"r"(CHUNK*8192),"r"(smem_u32(bar+i)):"memory");
   for(int j=0;j<CHUNK;j++) tma_2d(xs+(i*CHUNK+j)*4096,&tx,(i*CHUNK+j)*64,0,bar+i);
  }
 }
 float acc[16]={0};
 asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
 #pragma unroll
 for(int i=0;i<16/CHUNK;i++) {
  mbar_wait(bar+i,0);
  #pragma unroll
  for(int j=0;j<CHUNK;j++) {
   int k=i*CHUNK+j;
   uint64_t da=gmma_desc(sm+k*8192), db=gmma_desc(xs+k*4096);
   #pragma unroll
   for(int q=0;q<4;q++) wgmma_n32(acc,da+q*2,db+q*2,1);
   asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
   asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(DEPTH):"memory");
  }
 }
 asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
 int warp=threadIdx.x/32,l=threadIdx.x%32;
 #pragma unroll
 for(int j=0;j<4;j++)
 #pragma unroll
 for(int q=0;q<4;q++) ((__nv_bfloat16*)os)[(8*j+2*(l%4)+(q&1))*72+16*warp+l/4+8*(q>>1)]=__float2bfloat16(acc[4*j+q]);
 __syncthreads();
 for(int z=threadIdx.x;z<32*8;z+=128){int t=z/8,ch=z%8; if(t<M) *(uint4*)(out+t*8192+blockIdx.x*64+ch*8)=*(uint4*)(os+t*144+ch*16);}
}
void run(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  TORCH_CHECK(x.size(0) == 32 && x.size(1) == 1024 && x.is_contiguous() && out.is_contiguous(), "o_m32: operands");
  auto map = make_map(x.data_ptr(), x.size(0), 1024, 32);
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 205824);
  kern<<<128, 128, 205824, stream>>>((uint8_t*)w.data_ptr(), map, (__nv_bfloat16*)out.data_ptr(), x.size(0));
}

}  // namespace c_o_m32

// ===== case unpooler_m128: bkm: BKZ2b 128-row CTAs, decoding RS consumers, cluster-pair DSMEM split 2 (dev/percase/make_bkm_cases.py from dev/bkm.py)
namespace c_unpooler_m128 {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// WGMMA shared-memory descriptor, K-major with 128-byte swizzle: 8-row groups of 1024 bytes (stride byte offset),
// leading byte offset unused for swizzled K-major layouts, layout type 1 (128B swizzle) in bits 62-63.
__device__ __forceinline__ uint64_t gmma_desc(const void* p) {
    const uint32_t a = smem_u32(p);
    return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
// Pin the accumulators (CUTLASS's warpgroup_fence_operand): without it ptxas may define them with ordinary
// instructions inside a WGMMA pipeline stage and then serializes every wgmma (C7515).
template <int R> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t bg_mapa(const void* local, uint32_t rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(smem_u32(local)), "r"(rank));
    return remote;
}
// 16 bytes into another CTA's shared memory, completing on that CTA's mbarrier by byte count (no fence needed).
__device__ __forceinline__ void bg_st_async4(uint32_t remote, float4 v, uint32_t remote_bar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bg_wait_cluster(uint64_t* b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
// ---- bulk-fed swapped WGMMA engine ("bk"): see tools/make_bk_variant.py.
__device__ __forceinline__ void bk_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// ---- compressed bulk-fed swapped WGMMA engine ("bkz"), register-A form: see tools/make_bkz_variant.py, tools/bkz.py.
__device__ __forceinline__ uint32_t bkz_bitsel(uint32_t a, uint32_t b, uint32_t c) {  // (a & c) | (b & ~c)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// Four BF16 words from four sign/mantissa bytes s and four exponent bytes e: w = sign << 15 | e << 7 | mantissa.
__device__ __forceinline__ void bkz_words(uint32_t s, uint32_t e, uint32_t& w01, uint32_t& w23) {
    const uint32_t lo = bkz_bitsel(e << 7, s, 0x80808080u);  // low bytes: e & 1, mantissa
    const uint32_t hi = bkz_bitsel(s, e >> 1, 0x80808080u);  // high bytes: sign, e >> 1
    w01 = __byte_perm(lo, hi, 0x5140);
    w23 = __byte_perm(lo, hi, 0x7362);
}
// BKZ2b (dev/patch_bkz2b.py): eight elements' A-fragment words from their low bytes (loA: elements 0-3, loB: 4-7),
// their nibble word nw (bits 0-2 gA, 3 sB, 4-6 gB, 7 sA per byte) and the rows' high-byte bases c4 (bytes C', C', C'', C'').
__device__ __forceinline__ void bkz2b_words(uint32_t loA, uint32_t loB, uint32_t nw, uint32_t c4, uint32_t* f) {
    const uint32_t hiA = c4 + (nw & 0x87878787u);
    const uint32_t hiB = c4 + ((nw >> 4) & 0x07070707u) + ((nw << 4) & 0x80808080u);
    f[0] = __byte_perm(loA, hiA, 0x5140);
    f[1] = __byte_perm(loA, hiA, 0x7362);
    f[2] = __byte_perm(loB, hiB, 0x5140);
    f[3] = __byte_perm(loB, hiB, 0x7362);
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int scale_d) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
                 " wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}
template <int R> __device__ __forceinline__ void fence_frag(uint32_t* a) {
#pragma unroll
    for (int i = 0; i < R; i++) asm volatile("" : "+r"(a[i]) :: "memory");
}
// ---- lean bkz consumer helpers (dev/patch_bkz_percase.py): 32-bit shared addresses, pinned thread constants
__device__ __forceinline__ uint32_t bkl_pin(uint32_t v) {  // an opaque copy: ptxas keeps it, cannot recompute it
    asm volatile("mov.b32 %0, %0;" : "+r"(v));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u8(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t bkl_u32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ uint2 bkl_v2(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint4 bkl_v4(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ void bkl_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}"
                 :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bkl_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
// ---- fused two-box decode (dev/patch_bkz_fuse2.py): both boxes' shared loads first, straight-line decode, then the
// rare raw-box / raw-row patches; same output as bkz_decode_frag_a on each box
__device__ __forceinline__ void bkz_words_box_a(uint32_t h0, uint32_t h1, uint4 s0, uint4 s1, uint4 n, uint32_t* f) {
    const uint32_t b4 = __byte_perm(h0, h1, 0x4400);
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const uint32_t nw[4] = {n.x, n.y, n.z, n.w};
    {
#pragma unroll
        for (int q = 0; q < 4; q++) bkz2b_words(sw[2 * q], sw[2 * q + 1], nw[q], b4, f + 4 * q);
    }
}
__device__ __forceinline__ void bkz_patch_a(uint32_t cbox, int size, uint32_t h0, uint32_t h1, uint32_t* f,
                                            uint32_t o_raw, uint32_t o_rawbox) {
    if (size == 8192) {  // raw box: the fragments verbatim
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 v = bkl_v4(cbox + o_rawbox + 16 * j);
            f[4 * j] = v.x; f[4 * j + 1] = v.y; f[4 * j + 2] = v.z; f[4 * j + 3] = v.w;
        }
        return;
    }
    if (h0 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h0 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q] = bkl_u32(rr + 32 * q); f[4 * q + 2] = bkl_u32(rr + 32 * q + 16); }
    }
    if (h1 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h1 - 0xC0u) * 128u;
#pragma unroll
        for (int q = 0; q < 4; q++) { f[4 * q + 1] = bkl_u32(rr + 32 * q); f[4 * q + 3] = bkl_u32(rr + 32 * q + 16); }
    }
}
__device__ __forceinline__ void bkz_decode2_a(uint32_t c0, int sz0, int sz1, uint32_t* f, uint32_t o_hdr, uint32_t o_s,
                                              uint32_t o_n, uint32_t o_raw, uint32_t o_rawbox) {
    const uint32_t c1 = c0 + (uint32_t)sz0;
    const uint32_t h00 = bkl_u8(c0 + o_hdr), h01 = bkl_u8(c0 + o_hdr + 8);
    const uint32_t h10 = bkl_u8(c1 + o_hdr), h11 = bkl_u8(c1 + o_hdr + 8);
    const uint4 s00 = bkl_v4(c0 + o_s), s01 = bkl_v4(c0 + o_s + 16), n0 = bkl_v4(c0 + o_n);
    const uint4 s10 = bkl_v4(c1 + o_s), s11 = bkl_v4(c1 + o_s + 16), n1 = bkl_v4(c1 + o_n);
    bkz_words_box_a(h00, h01, s00, s01, n0, f);
    bkz_words_box_a(h10, h11, s10, s11, n1, f + 16);
    if (sz0 != 6208) bkz_patch_a(c0, sz0, h00, h01, f, o_raw, o_rawbox);  // warpgroup-uniform branch (box sizes)
    if (sz1 != 6208) bkz_patch_a(c1, sz1, h10, h11, f + 16, o_raw, o_rawbox);
}
// the largest x ring (cs .. xs slots) that fits beside the weight ring and the rest of shared memory
__host__ __device__ constexpr int bkz_xs_fit(int cs, int fixed, int xb, int xs) {
    return fixed + xs * (xb + 8) <= 227 * 1024 || xs <= cs ? xs : bkz_xs_fit(cs, fixed, xb, xs - 1);
}
static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
        TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled unavailable");
        fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
    }
    return fn;
}
static CUtensorMap make_map(const void* base, int64_t rows, int64_t k, int box_rows) {
    CUtensorMap m;
    cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)k * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}

__device__ __forceinline__ void wgmma_rs128(float* d, const uint32_t* a, uint64_t db) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
struct BkmFirst { int32_t o0[2 * 160]; };  // bkm: 2 per CTA (160 CTAs); bkn: 1 per CTA (320)
// bkz_patch_a for one k16 step q: raw box -> the fragments verbatim, raw rows -> their words
__device__ __forceinline__ void bkm_patch_q(uint32_t cbox, int size, uint32_t h0, uint32_t h1, uint32_t* f, int q,
                                            uint32_t o_raw, uint32_t o_rawbox) {
    if (size == 8192) {
        const uint4 v = bkl_v4(cbox + o_rawbox + 16 * q);
        f[0] = v.x; f[1] = v.y; f[2] = v.z; f[3] = v.w;
        return;
    }
    if (h0 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h0 - 0xC0u) * 128u;
        f[0] = bkl_u32(rr + 32 * q); f[2] = bkl_u32(rr + 32 * q + 16);
    }
    if (h1 >= 0xC0u) {
        const uint32_t rr = cbox + o_raw + (h1 - 0xC0u) * 128u;
        f[1] = bkl_u32(rr + 32 * q); f[3] = bkl_u32(rr + 32 * q + 16);
    }
}

template <int CS, int EX, int PD = 1>
struct BkmShape {
    static constexpr int WSLOT = 2 * 8192;        // both row tiles' boxes (raw-box capacity)
    static constexpr int XB = 128 * 128;          // x tile: 128 tokens x 64 k, 128B swizzle
    static constexpr int SLOT = WSLOT + XB;
    static constexpr int RING = CS * SLOT;
    static constexpr int OP = 2 * 128 + 16;       // staged BF16 token row pitch
    static constexpr int TBL = 132;
    static constexpr int THREADS = PD == 5 ? 256 : 2 * 128 + 32;  // PD 5: no producer warp (consumers refill)
    static constexpr int RB = EX == 2 ? 128 * 128 * 4 : EX ? 128 * 64 * 4 : 0;  // EX 1: the peer warpgroup's 64 rows, EX 2: all 128
    static constexpr int SMEM = RING + RB + (2 * CS + 3) * 8 + 2 * TBL * 4;
    static_assert(128 * OP <= RING, "bkm: output staging on the ring");
};

template <int CS, int SPLIT, int MODE, int EX, int PD>
__global__ void __launch_bounds__(PD == 5 ? 256 : 2 * 128 + 32, 1) bkm_kern(const uint8_t* __restrict__ wz, const int32_t* __restrict__ off,
                                                           const __grid_constant__ BkmFirst first,
                                                           const __grid_constant__ CUtensorMap tx,
                                                           __nv_bfloat16* __restrict__ out, float* __restrict__ ws,
                                                           int* __restrict__ cnt, int Nout, int K, int s0,
                                                           unsigned long long* __restrict__ stamps) {
    using G = BkmShape<CS, EX, PD>;
    static_assert(EX == 0 || SPLIT == 2, "bkm: EX 1 / 2 are the cluster-pair split 2");
    extern __shared__ __align__(1024) uint8_t smem[];
    float* recv = (float*)(smem + G::RING);
    uint64_t* full = (uint64_t*)(smem + G::RING + G::RB);
    uint64_t* empty = full + CS;
    uint64_t* rbar = empty + CS;
    int* tgt = (int*)(rbar + 1);
    int32_t* soff = (int32_t*)(rbar + 3);
    const int p = blockIdx.x, ks = blockIdx.y;
    const int KT = K / 64;
    // EX 2: rank 0 (the owner) runs stages [0, s0), rank 1 the rest
    const int st0 = EX == 2 ? (ks ? s0 : 0) : ks * KT / SPLIT, NS = EX == 2 ? (ks ? KT - s0 : s0) : (ks + 1) * KT / SPLIT - st0;
    const int cta = p * SPLIT + ks;
    unsigned long long t_entry = 0, t_first = 0, t_loop = 0, t_cw = 0, t_rb = 0, c_first = 0, c_loop = 0;
    if (stamps) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_entry));
    if (threadIdx.x == (PD == 5 ? 0 : 256)) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < CS; s++) { mbar_init(full + s, 1); mbar_init(empty + s, PD == 4 ? 4 : 8); }
        if constexpr (EX >= 1) {
            mbar_init(rbar, 1);
            mbar_expect_tx(rbar, (uint32_t)(EX == 2 && ks ? 0 : G::RB));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        mbar_expect_tx(full, 2 * 8192 + G::XB);
        bk_bulk_g2s(smem, wz + first.o0[2 * cta], 8192, full);
        bk_bulk_g2s(smem + 8192, wz + first.o0[2 * cta + 1], 8192, full);
        tma_2d(smem + G::WSLOT, &tx, st0 * 64, 0, full);
    }
    {
        const int32_t* b0 = off + (size_t)(2 * p) * KT + st0;
        const int32_t* b1 = b0 + KT;
        for (int e = threadIdx.x; e <= NS; e += G::THREADS) { soff[e] = b0[e]; soff[G::TBL + e] = b1[e]; }
    }
    if constexpr (SPLIT > 1 && EX == 0) {
        if (ks == 0 && threadIdx.x == 0) {
            const int old = atomicAdd(cnt + p, 1);
            *tgt = (old / SPLIT + 1) * SPLIT;
        }
    }
    __syncthreads();
    if constexpr (EX >= 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    auto load_stage = [&](int i) {  // PD 5: stage i into its slot (the slot's previous stage is fully consumed)
        const int s = i % CS;
        uint8_t* sl = smem + s * G::SLOT;
        const int32_t a0 = soff[i], a1 = soff[G::TBL + i];
        const uint32_t n0 = (uint32_t)(soff[i + 1] - a0), n1 = (uint32_t)(soff[G::TBL + i + 1] - a1);
        mbar_expect_tx(full + s, n0 + n1 + G::XB);
        bk_bulk_g2s(sl, wz + a0, n0, full + s);
        bk_bulk_g2s(sl + 8192, wz + a1, n1, full + s);
        tma_2d(sl + G::WSLOT, &tx, (st0 + i) * 64, 0, full + s);
    };
    if constexpr (PD == 5) {
        if (threadIdx.x == 0)
            for (int i = 1; i < CS && i < NS; i++) load_stage(i);
    }
    if (threadIdx.x >= 256) {
        if (threadIdx.x == 256) {
            for (int i = 1; i < NS; i++) {
                const int s = i % CS;
                if (i >= CS) mbar_wait(empty + s, ((i / CS) - 1) & 1);
                uint8_t* sl = smem + s * G::SLOT;
                const int32_t a0 = soff[i], a1 = soff[G::TBL + i];
                const uint32_t n0 = (uint32_t)(soff[i + 1] - a0), n1 = (uint32_t)(soff[G::TBL + i + 1] - a1);
                const bool nox = (MODE & 2) && i >= CS;  // ablation: x tile loaded only on the first ring fill
                const bool now = (MODE & 4) && i >= CS;  // ablation: W boxes too (compute-only after the first fill)
                if (now) {
                    mbar_arrive(full + s);
                    continue;
                }
                mbar_expect_tx(full + s, n0 + n1 + (nox ? 0 : G::XB));
                bk_bulk_g2s(sl, wz + a0, n0, full + s);
                bk_bulk_g2s(sl + 8192, wz + a1, n1, full + s);
                if (!nox) tma_2d(sl + G::WSLOT, &tx, (st0 + i) * 64, 0, full + s);
            }
        }
        return;
    }
    const int g = threadIdx.x / 128, t = threadIdx.x % 128;
    constexpr int NACC = PD >= 4 ? 128 : 64;  // PD 4: all 128 rows (both row tiles) per warpgroup
    float acc[NACC];
#pragma unroll
    for (int q = 0; q < NACC; q++) acc[q] = 0.f;
    uint32_t fa[16], fb[16], fc[16];
#pragma unroll
    for (int q = 0; q < 16; q++) { fa[q] = q; fb[q] = 2 * q; fc[q] = 3 * q; }
    const int32_t* so = soff + g * G::TBL;
    const uint32_t a_ring = smem_u32(smem) + (uint32_t)(g * 8192), a_full = smem_u32(full), a_empty = smem_u32(empty);
    const uint32_t o_hdr = bkl_pin((uint32_t)((t / 32) * 16 + (t % 32) / 4)), o_s = bkl_pin(64u + 32u * (uint32_t)t);
    const uint32_t o_n = bkl_pin(64u + 4096u + 16u * (uint32_t)t), o_raw = bkl_pin(6208u + 4u * (uint32_t)(t % 4));
    const uint32_t o_rawbox = bkl_pin(64u * (uint32_t)t);
    const uint32_t d0 = (uint32_t)gmma_desc(smem + G::WSLOT);
    auto decode = [&](int i, uint32_t* f) {
        const int s = i % CS;
        bkl_wait(a_full + 8u * (uint32_t)s, (uint32_t)((i / CS) & 1));
        const uint32_t cbox = a_ring + (uint32_t)s * (uint32_t)G::SLOT;
        const int size = so[i + 1] - so[i];
        const uint32_t h0 = bkl_u8(cbox + o_hdr), h1 = bkl_u8(cbox + o_hdr + 8);
        if (MODE & 8) return;  // ablation: no decode (stale fragments)
        const uint4 s0 = bkl_v4(cbox + o_s), s1 = bkl_v4(cbox + o_s + 16), n = bkl_v4(cbox + o_n);
        bkz_words_box_a(h0, h1, s0, s1, n, f);
        if (size != 6208) bkz_patch_a(cbox, size, h0, h1, f, o_raw, o_rawbox);
    };
    auto issue = [&](int i, uint32_t* f) {
        const int s = i % CS;
        const uint32_t dl = d0 + (((uint32_t)s * (uint32_t)G::SLOT) >> 4);
        fence_frag<16>(f);
        fence_acc<64>(acc);
        if (MODE & 16) {  // ablation: no WGMMA (decode only)
#pragma unroll
            for (int q = 0; q < 16; q++) acc[q] += __uint_as_float(f[q] & 0x3fffffffu);
            return;
        }
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int q = 0; q < 4; q++) wgmma_rs128(acc, f + 4 * q, ((uint64_t)0x40000040u << 32) | (uint64_t)(dl + 2u * q));
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        fence_acc<64>(acc);
    };
    auto retire = [&](int i) {  // stage i's WGMMAs are complete: free its slot (one arrive per warp)
        if (i + CS < NS && t % 32 == 0) bkl_arrive(a_empty + 8u * (uint32_t)(i % CS));
    };
    if constexpr (PD >= 4) {
        // Ping-pong: warpgroup g takes stages g, g + 2, ...: decodes both row tiles' boxes, issues 8 WGMMAs (two
        // 64-row accumulator halves), waits for them and frees the slot; its decode runs under the other warpgroup's
        // WGMMAs.
        uint32_t fr[32];
        const uint32_t base = smem_u32(smem);
        for (int i = g; i < NS; i += 2) {
            const int sl = i % CS;
            bkl_wait(a_full + 8u * (uint32_t)sl, (uint32_t)((i / CS) & 1));
            const uint32_t c0 = base + (uint32_t)sl * (uint32_t)G::SLOT, c1 = c0 + 8192u;
            const int z0 = soff[i + 1] - soff[i], z1 = soff[G::TBL + i + 1] - soff[G::TBL + i];
            const uint32_t h00 = bkl_u8(c0 + o_hdr), h01 = bkl_u8(c0 + o_hdr + 8);
            const uint32_t h10 = bkl_u8(c1 + o_hdr), h11 = bkl_u8(c1 + o_hdr + 8);
            const uint4 s00 = bkl_v4(c0 + o_s), s01 = bkl_v4(c0 + o_s + 16), n0 = bkl_v4(c0 + o_n);
            const uint4 s10 = bkl_v4(c1 + o_s), s11 = bkl_v4(c1 + o_s + 16), n1 = bkl_v4(c1 + o_n);
            bkz_words_box_a(h00, h01, s00, s01, n0, fr);
            bkz_words_box_a(h10, h11, s10, s11, n1, fr + 16);
            if (z0 != 6208) bkz_patch_a(c0, z0, h00, h01, fr, o_raw, o_rawbox);
            if (z1 != 6208) bkz_patch_a(c1, z1, h10, h11, fr + 16, o_raw, o_rawbox);
            if (stamps && i == g) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_first)); c_first = clock64(); }
            const uint32_t dl = d0 + (((uint32_t)sl * (uint32_t)G::SLOT) >> 4);
            fence_frag<32>(fr);
            fence_acc<128>(acc);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int q = 0; q < 4; q++) {
                wgmma_rs128(acc, fr + 4 * q, ((uint64_t)0x40000040u << 32) | (uint64_t)(dl + 2u * q));
                wgmma_rs128(acc + 64, fr + 16 + 4 * q, ((uint64_t)0x40000040u << 32) | (uint64_t)(dl + 2u * q));
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            fence_acc<128>(acc);
            fence_frag<32>(fr);
            if constexpr (PD == 5) {
                if (i + CS < NS) {
                    asm volatile("bar.sync %0, 128;" :: "r"(2 + g) : "memory");  // the whole warpgroup is done with the slot
                    if (t == 0) load_stage(i + CS);
                }
            } else if (i + CS < NS && t % 32 == 0) bkl_arrive(a_empty + 8u * (uint32_t)sl);
        }
    } else {
    decode(0, fa);
    if (stamps) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_first)); c_first = clock64(); }
    issue(0, fa);
    if constexpr (PD == 3) {
        // half-stage groups (rs_interf mode 17): per stage, decode k16 steps 0-1 -> 2 WGMMAs -> commit, decode 2-3 ->
        // 2 WGMMAs -> commit; wait_group 1 after each commit (the other half's group stays queued while decoding).
        // Stage 0 was decoded whole into fa and issued as one group above.
        uint32_t fx[8], fy[8];
        for (int j = 1; j < NS; j++) {
            const int sj = j % CS;
            bkl_wait(a_full + 8u * (uint32_t)sj, (uint32_t)((j / CS) & 1));
            const uint32_t cbox = a_ring + (uint32_t)sj * (uint32_t)G::SLOT;
            const int size = so[j + 1] - so[j];
            const uint32_t h0 = bkl_u8(cbox + o_hdr), h1 = bkl_u8(cbox + o_hdr + 8);
            const uint4 w0 = bkl_v4(cbox + o_s), w1 = bkl_v4(cbox + o_s + 16), nn = bkl_v4(cbox + o_n);
            const uint32_t c4 = __byte_perm(h0, h1, 0x4400);
            const uint32_t dl = d0 + (((uint32_t)sj * (uint32_t)G::SLOT) >> 4);
            // half 0
            bkz2b_words(w0.x, w0.y, nn.x, c4, fx);
            bkz2b_words(w0.z, w0.w, nn.y, c4, fx + 4);
            if (size != 6208) { bkm_patch_q(cbox, size, h0, h1, fx, 0, o_raw, o_rawbox); bkm_patch_q(cbox, size, h0, h1, fx + 4, 1, o_raw, o_rawbox); }
            fence_frag<8>(fx);
            fence_acc<64>(acc);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            wgmma_rs128(acc, fx, ((uint64_t)0x40000040u << 32) | (uint64_t)(dl + 0u));
            wgmma_rs128(acc, fx + 4, ((uint64_t)0x40000040u << 32) | (uint64_t)(dl + 2u));
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            fence_acc<64>(acc);
            fence_frag<8>(fy);
            retire(j - 1);  // the previous stage's last group is complete
            // half 1
            bkz2b_words(w1.x, w1.y, nn.z, c4, fy);
            bkz2b_words(w1.z, w1.w, nn.w, c4, fy + 4);
            if (size != 6208) { bkm_patch_q(cbox, size, h0, h1, fy, 2, o_raw, o_rawbox); bkm_patch_q(cbox, size, h0, h1, fy + 4, 3, o_raw, o_rawbox); }
            fence_frag<8>(fy);
            fence_acc<64>(acc);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            wgmma_rs128(acc, fy, ((uint64_t)0x40000040u << 32) | (uint64_t)(dl + 4u));
            wgmma_rs128(acc, fy + 4, ((uint64_t)0x40000040u << 32) | (uint64_t)(dl + 6u));
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            fence_acc<64>(acc);
            fence_frag<8>(fx);
        }
    } else if constexpr (PD == 2) {
        // three fragment buffers, two WGMMA groups queued while the next stage decodes: step(j) decodes stage j into
        // the buffer stage j - 3 used (complete: the previous step waited down to two groups), issues it, waits for
        // stage j - 2's group and frees its slot.
        auto step = [&](int j, uint32_t* f) {
            decode(j, f);
            issue(j, f);
            asm volatile("wgmma.wait_group.sync.aligned 2;" ::: "memory");
            fence_acc<64>(acc);
            fence_frag<16>(fa); fence_frag<16>(fb); fence_frag<16>(fc);
            if (j >= 2) retire(j - 2);
        };
        if (NS > 1) step(1, fb);
        int j = 2;
        for (; j + 2 < NS; j += 3) { step(j, fc); step(j + 1, fa); step(j + 2, fb); }
        if (j < NS) step(j, fc);
        if (j + 1 < NS) step(j + 1, fa);
    } else {
    int i = 1;
    for (; i + 1 < NS; i += 2) {
        decode(i, fb);
        issue(i, fb);
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        fence_acc<64>(acc);
        fence_frag<16>(fa);
        retire(i - 1);
        decode(i + 1, fa);
        issue(i + 1, fa);
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        fence_acc<64>(acc);
        fence_frag<16>(fb);
        retire(i);
    }
    if (i < NS) {
        decode(i, fb);
        issue(i, fb);
    }
    }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    fence_acc<NACC>(acc);
    if (stamps) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_loop)); c_loop = clock64(); }
    if constexpr (PD >= 4) {
        // swap halves through shared memory: warpgroup g ends with rows 64 g .. 64 g + 63 of the CTA's partial in
        // acc[0 .. 63], as in the other modes
        asm volatile("bar.sync 1, 256;" ::: "memory");  // both warpgroups' WGMMAs retired: the ring is free
        float* xdst = (float*)smem + (1 - g) * 8192;
        const float* xsrc = (const float*)smem + g * 8192;
        if (g == 0) {
#pragma unroll
            for (int j4 = 0; j4 < 16; j4++)
                *(float4*)(xdst + (j4 * 128 + t) * 4) = make_float4(acc[64 + 4 * j4], acc[65 + 4 * j4], acc[66 + 4 * j4], acc[67 + 4 * j4]);
        } else {
#pragma unroll
            for (int j4 = 0; j4 < 16; j4++)
                *(float4*)(xdst + (j4 * 128 + t) * 4) = make_float4(acc[4 * j4], acc[1 + 4 * j4], acc[2 + 4 * j4], acc[3 + 4 * j4]);
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (g == 0) {
#pragma unroll
            for (int j4 = 0; j4 < 16; j4++) {
                const float4 v = *(const float4*)(xsrc + (j4 * 128 + t) * 4);
                acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
            }
        } else {
#pragma unroll
            for (int j4 = 0; j4 < 16; j4++) {
                const float4 v = *(const float4*)(xsrc + (j4 * 128 + t) * 4);
                acc[4 * j4] = acc[64 + 4 * j4] + v.x; acc[4 * j4 + 1] = acc[65 + 4 * j4] + v.y;
                acc[4 * j4 + 2] = acc[66 + 4 * j4] + v.z; acc[4 * j4 + 3] = acc[67 + 4 * j4] + v.w;
            }
        }
    }
    const int hct = threadIdx.x;
    if constexpr (EX == 2) {
        // One-sided cluster pair: rank 1 (fewer stages) pushes both warpgroups' accumulators into rank 0's receive
        // buffer and is done; rank 0 adds them and stores all 128 rows.
        asm volatile("bar.sync 1, 256;" ::: "memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (stamps) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_cw));
        if (ks) {
            if (!(MODE & 1)) {
                const uint32_t rdst = bg_mapa(recv + (g * 2048 + t) * 4, 0u), rb = bg_mapa(rbar, 0u);
#pragma unroll
                for (int j4 = 0; j4 < 16; j4++)
                    bg_st_async4(rdst + j4 * 2048, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            }
            return;
        }
        if (!(MODE & 1)) {
            bg_wait_cluster(rbar, 0);
            if (stamps) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_rb));
#pragma unroll
            for (int j4 = 0; j4 < 16; j4++) {
                const float4 v = *(const float4*)(recv + (g * 2048 + j4 * 128 + t) * 4);
                acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
            }
        }
    }
    if constexpr (EX == 1) {
        // Cluster pair (the two split-K ranks): rank r owns row tile 2p + r (warpgroup r's rows). The other warpgroup
        // pushes its accumulators into the peer's receive buffer (st.async, completing on its rbar) and is done.
        asm volatile("bar.sync 1, 256;" ::: "memory");  // both warpgroups' WGMMAs retired: the ring is free
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (stamps) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_cw));
        if (g != ks) {
            if (!(MODE & 1)) {
                const uint32_t rdst = bg_mapa(recv + t * 4, (uint32_t)(1 - ks)), rb = bg_mapa(rbar, (uint32_t)(1 - ks));
#pragma unroll
                for (int j4 = 0; j4 < 16; j4++)
                    bg_st_async4(rdst + j4 * 2048, make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]), rb);
            }
            return;
        }
        if (!(MODE & 1)) {
            bg_wait_cluster(rbar, 0);
            if (stamps) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_rb));
#pragma unroll
            for (int j4 = 0; j4 < 16; j4++) {
                const float4 v = *(const float4*)(recv + (j4 * 128 + t) * 4);
                acc[4 * j4] += v.x; acc[4 * j4 + 1] += v.y; acc[4 * j4 + 2] += v.z; acc[4 * j4 + 3] += v.w;
            }
        }
        constexpr int OP64 = 64 * 2 + 16;
        uint8_t* ost = smem + g * 128 * OP64;
        const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
#pragma unroll
        for (int j = 0; j < 16; j++)
#pragma unroll
            for (int q = 0; q < 4; q++)
                *(__nv_bfloat16*)(ost + (8 * j + 2 * (l % 4) + (q & 1)) * OP64 + (16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                    __float2bfloat16(acc[4 * j + q]);
        asm volatile("bar.sync 2, 128;" ::: "memory");
        const int col0 = p * 128 + g * 64;
#pragma unroll 4
        for (int e = t; e < 128 * 8; e += 128) {
            const int tok = e / 8, ch = e % 8;
            *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(ost + tok * OP64 + ch * 16);
        }
        if (stamps && t == 0) {
            unsigned long long t_end;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));
            const int b = blockIdx.y * gridDim.x + blockIdx.x;
            stamps[4 * b] = t_entry; stamps[4 * b + 1] = t_first; stamps[4 * b + 2] = t_loop; stamps[4 * b + 3] = t_end;
            unsigned long long* x8 = stamps + 4 * 160 * 4 + 4 * b;
            x8[0] = t_cw; x8[1] = t_rb; x8[2] = c_first; x8[3] = c_loop;
        }
        return;
    }
    if constexpr (EX == 0 && SPLIT > 1 && !(MODE & 1)) {
        float* base = ws + (size_t)p * (SPLIT - 1) * 256 * 64;
        if (ks > 0) {
            float* dst = base + (size_t)(ks - 1) * 256 * 64;
#pragma unroll
            for (int j4 = 0; j4 < 16; j4++)
                __stcg(reinterpret_cast<float4*>(dst + (j4 * 256 + hct) * 4),
                       make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]));
            __threadfence();
            asm volatile("bar.sync 1, 256;" ::: "memory");
            if (threadIdx.x == 0) atomicAdd(cnt + p, 1);
            if (stamps && threadIdx.x == 0) {
                unsigned long long t_end;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));
                const int b = blockIdx.y * gridDim.x + blockIdx.x;
                stamps[4 * b] = t_entry; stamps[4 * b + 1] = t_first; stamps[4 * b + 2] = t_loop; stamps[4 * b + 3] = t_end;
            }
            return;
        }
        const int target = *reinterpret_cast<volatile int*>(tgt);
        int v;
        do {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(cnt + p) : "memory");
        } while (v - target < 0);
#pragma unroll
        for (int r = 0; r < SPLIT - 1; r++) {
            const float* src = base + (size_t)r * 256 * 64;
#pragma unroll
            for (int j4 = 0; j4 < 16; j4++) {
                const float4 t4 = __ldcg(reinterpret_cast<const float4*>(src + (j4 * 256 + hct) * 4));
                acc[4 * j4] += t4.x; acc[4 * j4 + 1] += t4.y; acc[4 * j4 + 2] += t4.z; acc[4 * j4 + 3] += t4.w;
            }
        }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    const int w = (threadIdx.x / 32) % 4, l = threadIdx.x % 32;
#pragma unroll
    for (int j = 0; j < 16; j++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            *(__nv_bfloat16*)(smem + (8 * j + 2 * (l % 4) + (q & 1)) * G::OP + (64 * g + 16 * w + l / 4 + 8 * (q >> 1)) * 2) =
                __float2bfloat16(acc[4 * j + q]);
    asm volatile("bar.sync 1, 256;" ::: "memory");
    const int col0 = p * 128;
    if ((MODE & 1) && ks > 0) return;  // ablation: no handoff, the owner stores its own partial
#pragma unroll 4
    for (int e = threadIdx.x; e < 128 * 16; e += 256) {
        const int tok = e / 16, ch = e % 16;
        *(uint4*)(out + (size_t)tok * Nout + col0 + ch * 8) = *(const uint4*)(smem + tok * G::OP + ch * 16);
    }
    if (stamps && threadIdx.x == 0) {
        unsigned long long t_end;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));
        const int b = blockIdx.y * gridDim.x + blockIdx.x;
        stamps[4 * b] = t_entry; stamps[4 * b + 1] = t_first; stamps[4 * b + 2] = t_loop; stamps[4 * b + 3] = t_end;
        unsigned long long* x8 = stamps + 4 * 160 * 4 + 4 * b;
        x8[0] = t_cw; x8[1] = t_rb; x8[2] = c_first; x8[3] = c_loop;
    }
}

template <int CS, int SPLIT, int MODE, int EX, int PD>
void bkm_launch(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out,
                torch::Tensor ws, torch::Tensor cnt, torch::Tensor st, int64_t s0) {
    using G = BkmShape<CS, EX, PD>;
    auto kern = bkm_kern<CS, SPLIT, MODE, EX, PD>;
    const int M = (int)x.size(0), K = (int)x.size(1), Nout = (int)out.size(1);
    TORCH_CHECK(M == 128 && Nout % 128 == 0 && K % 64 == 0 && K / 64 + 1 <= G::TBL, "bkm: shape");
    const int ctas = Nout / 128 * SPLIT;
    TORCH_CHECK(ctas <= 160 && first.numel() == 2 * ctas && first.device().is_cpu(), "bkm: first offsets");
    static bool init = false;
    if (!init) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, G::SMEM));
        cudaFuncAttributes a;
        C10_CUDA_CHECK(cudaFuncGetAttributes(&a, kern));
        init = true;
    }
    BkmFirst f = {};
    for (int i = 0; i < 2 * ctas; i++) f.o0[i] = first.data_ptr<int32_t>()[i];
    const CUtensorMap tx = make_map(x.data_ptr(), M, K, 128);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(Nout / 128), SPLIT);
    cfg.blockDim = dim3(G::THREADS);
    cfg.dynamicSmemBytes = G::SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = SPLIT; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = EX ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), (const int32_t*)off.data_ptr(), f, tx,
                                      (__nv_bfloat16*)out.data_ptr(), (float*)ws.data_ptr(), (int*)cnt.data_ptr(), Nout, K, (int)s0,
                                      st.numel() ? (unsigned long long*)st.data_ptr() : nullptr));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void run(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    torch::Tensor e = torch::empty({0}, x.options().dtype(torch::kInt64));
    bkm_launch<6, 2, 0, 1, 1>(w, off, first, x, out, e, e, e, 0);
}

}  // namespace c_unpooler_m128

// ---- bindings
void qkv_gate_m1(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) { c_qkv_gate_m1::run(w, off, first, x, out); }
void qkv_gate_m8(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) { c_qkv_gate_m8::run(w, off, first, x, out); }
void qkv_gate_m16(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) { c_qkv_gate_m16::run(w, off, first, x, out); }
void qkv_gate_m32(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) { c_qkv_gate_m32::run(w, off, first, x, out); }
void qkv_gate_m256(torch::Tensor x, torch::Tensor wpk, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, torch::Tensor tst) { c_qkv_gate_m256::run(x, wpk, out, ws, cnt, tst); }
void pooler_m1(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) { c_pooler_m1::run(w, off, first, x, out); }
void pooler_m8(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) { c_pooler_m8::run(w, off, first, x, out); }
void pooler_m16(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) { c_pooler_m16::run(w, off, first, x, out); }
void pooler_m32(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) { c_pooler_m32::run(w, off, first, x, out); }
void unpooler_m16(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) { c_unpooler_m16::run(w, off, first, x, out); }
void unpooler_m32(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) { c_unpooler_m32::run(w, off, first, x, out); }
void router_m1(torch::Tensor w, torch::Tensor x, torch::Tensor out) { c_router_m1::run(w, x, out); }
void router_m8(torch::Tensor w, torch::Tensor x, torch::Tensor out) { c_router_m8::run(w, x, out); }
void router_m16(torch::Tensor w, torch::Tensor x, torch::Tensor out) { c_router_m16::run(w, x, out); }
void router_m32(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, torch::Tensor ws, torch::Tensor tcnt) { c_router_m32::run(w, x, out, cnt, ws, tcnt); }
void router_m128(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, torch::Tensor ws, torch::Tensor tcnt) { c_router_m128::run(w, x, out, cnt, ws, tcnt); }
void router_m256(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, torch::Tensor ws, torch::Tensor tcnt) { c_router_m256::run(w, x, out, cnt, ws, tcnt); }
void o_m16(torch::Tensor w, torch::Tensor x, torch::Tensor out) { c_o_m16::run(w, x, out); }
void o_m32(torch::Tensor w, torch::Tensor x, torch::Tensor out) { c_o_m32::run(w, x, out); }
void unpooler_m128(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out) { c_unpooler_m128::run(w, off, first, x, out); }
"""
PC_CPP = """void qkv_gate_m1(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out);\nvoid qkv_gate_m8(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out);\nvoid qkv_gate_m16(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out);\nvoid qkv_gate_m32(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out);\nvoid qkv_gate_m256(torch::Tensor x, torch::Tensor wpk, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, torch::Tensor tst);\nvoid pooler_m1(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out);\nvoid pooler_m8(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out);\nvoid pooler_m16(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out);\nvoid pooler_m32(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out);\nvoid unpooler_m16(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out);\nvoid unpooler_m32(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out);\nvoid router_m1(torch::Tensor w, torch::Tensor x, torch::Tensor out);\nvoid router_m8(torch::Tensor w, torch::Tensor x, torch::Tensor out);\nvoid router_m16(torch::Tensor w, torch::Tensor x, torch::Tensor out);\nvoid router_m32(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, torch::Tensor ws, torch::Tensor tcnt);\nvoid router_m128(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, torch::Tensor ws, torch::Tensor tcnt);\nvoid router_m256(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, torch::Tensor ws, torch::Tensor tcnt);\nvoid o_m16(torch::Tensor w, torch::Tensor x, torch::Tensor out);\nvoid o_m32(torch::Tensor w, torch::Tensor x, torch::Tensor out);\nvoid unpooler_m128(torch::Tensor w, torch::Tensor off, torch::Tensor first, torch::Tensor x, torch::Tensor out);"""
PC_FUNCS = ['qkv_gate_m1', 'qkv_gate_m8', 'qkv_gate_m16', 'qkv_gate_m32', 'qkv_gate_m256', 'pooler_m1', 'pooler_m8', 'pooler_m16', 'pooler_m32', 'unpooler_m16', 'unpooler_m32', 'router_m1', 'router_m8', 'router_m16', 'router_m32', 'router_m128', 'router_m256', 'o_m16', 'o_m32', 'unpooler_m128']
_pc_ext = None


def _pc_module():
    global _pc_ext
    if _pc_ext is None:
        _pc_ext = load_inline(name=EXTENSION, cpp_sources=PC_CPP, cuda_sources=PC_CUDA, functions=PC_FUNCS,
                              extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
                              verbose=False)
    return _pc_ext


NK = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096), "router": (256, 8192)}
RZ_WS_ELEMS, RZ_TCNT = 256 * 8192, 8192
RZ_SPLIT = {32: 13, 128: 8, 256: 8}  # each rz case's split-K (its own per-split tile-counter slice)
ROUTER1_KEY = "router_r8"  # router m 1's weights: router_r8 (3-byte rows) or router_r8z (z format, variant kernel)
RAW_P = {}  # (layer, m) -> P: that case's own bkz buffer with every P-th k box raw (mixed format)
BKZ_FALLBACK_RATIO = 0.85  # a layer whose encoding does not shrink below this runs the torch fallback (never on real weights)
def pack_rz(hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    """[N, K] hi and lo -> [N / 64][K / 64][hi, lo][64 rows][8 chunks][8] (the bk engine's swizzled boxes, pack_bk,
    interleaved): one rz stage of KC k tiles of a 64-row tile is one contiguous KC x 16 KB block. Lossless."""
    n, k = hi.shape
    return torch.stack((pack_bk(hi).view(n // 64, k // 64, 4096), pack_bk(lo).view(n // 64, k // 64, 4096)),
                       dim=2).contiguous()


def router_encode8(w: torch.Tensor):
    """FP32 router weights [N, K] -> (hi' BF16 [N, K], lo bytes uint8 [N, K]) with w ~= hi' + lo, lo = +-(1 + m / 128)
    ulp(hi') (byte = sign << 7 | m), |w - hi'| in [ulp(hi'), 2 ulp(hi')); hi' is the BF16 RNE value of w stepped by 1-2
    ulps (the first that fits). None if any weight has no such encoding or the error exceeds 2^-14 relative."""
    w = w.float().contiguous()
    h0 = w.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    hi = torch.zeros_like(h0)
    lob = torch.zeros_like(h0)
    done = torch.zeros(w.shape, dtype=torch.bool, device=w.device)
    for d in (-1, 1, -2, 2):
        c = h0 + d
        e = (c >> 7) & 0xFF
        same_sign = ((c >> 15) & 1) == ((h0 >> 15) & 1)
        ok = (~done) & same_sign & (e >= 8) & (e <= 254) & (c >= 0) & (c <= 0xFFFF)
        hf = (c.clamp(0, 0xFFFF) << 16).view(torch.float32)
        lo = w - hf  # exact: hf is within a few BF16 ulps of w (same sign)
        u = torch.ldexp(torch.ones_like(w), (e - 134).clamp(-140, 120))
        a = lo.abs() / u
        mq = torch.round((a - 1.0) * 128.0)
        ok = ok & (a >= 1.0) & (a < 2.0) & (mq <= 127)
        byte = (lo < 0).to(torch.int32) << 7 | mq.clamp(0, 127).to(torch.int32)
        hi = torch.where(ok, c, hi)
        lob = torch.where(ok, byte, lob)
        done |= ok
    # Exact zeros (torch.randn draws ~1 in 2M) have no hi' + lo pair: hi' = 2^-119 (exponent 8, the decoders' minimum)
    # and lo = -2^-126 (byte: sign, m 0) rebuild a ~1.5e-36 weight instead (dev/patch_enc8_zero.py).
    zero = (~done) & (w == 0)
    hi = torch.where(zero, torch.full_like(hi, 8 << 7), hi)
    lob = torch.where(zero, torch.full_like(lob, 0x80), lob)
    done |= zero
    if not bool(done.all()):
        return None
    hf = (hi << 16).view(torch.float32).double()
    e = (hi >> 7) & 0xFF
    lo_rec = torch.where((lob >> 7) == 1, -1.0, 1.0).double() * (1.0 + (lob & 0x7F).double() / 128.0) * \
        torch.ldexp(torch.ones_like(hf), e - 134)
    rel = ((hf + lo_rec) - w.double()).abs() / w.double().abs().clamp_min(1e-30)
    if float(rel.max()) > 2.0 ** -14:  # <= (ulp / 256) / (126 ulp) ~= 3.1e-5 by construction
        return None
    return hi.to(torch.int16).view(torch.bfloat16).view(w.shape), lob.to(torch.uint8)


def pack_rk8(hi: torch.Tensor, lob: torch.Tensor) -> torch.Tensor:
    """rk8 units [N / 16][K / 32][1536 bytes]: hi' in pack_frag order, then the lo bytes [g 8][t 4][h 2][j 8]."""
    n, k = hi.shape
    hp = pack_frag(hi).view(n // 16, k // 32, 512).view(torch.uint8).view(n // 16, k // 32, 1024)
    lp = lob.view(n // 16, 2, 8, k // 32, 4, 8).permute(0, 3, 2, 4, 1, 5).reshape(n // 16, k // 32, 512)
    return torch.cat([hp, lp], dim=2).contiguous().view(-1)


def pack_frag(w: torch.Tensor) -> torch.Tensor:
    """[N, K] -> fragment order: [N/16 tiles][K/32 steps][half h][g 8][t 4][8], where row = 16 tile
    + 8h + g and k = 32 step + 8t + j. A lossless permutation of the same BF16 values."""
    n, k = w.shape
    return w.view(n // 16, 2, 8, k // 32, 4, 8).permute(0, 3, 1, 2, 4, 5).contiguous().view(n, k)


def pack_bk(w: torch.Tensor) -> torch.Tensor:
    """[N, K] -> [N / 64][K / 64][64 rows][8 chunks][8]: each (row tile, k tile) box of the bk engine is one contiguous
    8 KB block in the 128-byte-swizzled image WGMMA reads (16-byte chunk c of row r at position c ^ (r % 8)). A
    lossless permutation of the same BF16 values."""
    n, k = w.shape
    t = w.view(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)  # [rt][kt][r][c][8]
    r = torch.arange(64, device=w.device)
    c = torch.arange(8, device=w.device)
    idx = (c[None, :] ^ (r[:, None] & 7))  # new position p holds chunk p ^ (r % 8)
    return t[:, :, r[:, None], idx].contiguous().view(n, k)


def _bkz_frag_index(device):
    """[128 threads, 32 words] -> flat index row * 64 + k into a box's [64, 64] words (tools/bkz.py frag_index)."""
    t = torch.arange(128, device=device)[:, None]
    j = torch.arange(32, device=device)[None, :]
    w, l = t // 32, t % 32
    s, a, p = j // 8, (j // 2) % 4, j % 2
    return (16 * w + l // 4 + 8 * (a & 1)) * 64 + 16 * s + 2 * (l % 4) + p + 8 * (a >> 1)


def bkz_encode(w: torch.Tensor, fmt: int = 0, force_p: int = 0):
    """BKZ2 (tools/bkz.py) of a BF16 weight [N, K]: (uint8 buffer, int32 box offsets [boxes + 1]). Every 64 x 64 box
    is packed (6208 + 128 raw rows) or raw (8192), its words in WGMMA A-fragment order; lossless for every bit
    pattern."""
    n, k = w.shape
    nb = (n // 64) * (k // 64)
    dev = w.device
    u = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3)
    u = u.reshape(nb, 64, 64)                                                # [box][row][k]
    e = (u >> 7) & 0xFF
    base = e.amax(-1)                                                        # [nb, 64]
    c7 = (base >> 1) - 7                                                     # BKZ2b: high-byte base C'
    if fmt == 1:
        row_raw = (c7 < 0) | ((e.amin(-1) >> 1) < c7)
    else:
        row_raw = (base >= 0xC0) | ((base - e.amin(-1)) > 15)
    nraw = row_raw.sum(-1)                                                   # [nb]
    box_raw = nraw >= 16
    if force_p:
        box_raw = box_raw | ((torch.arange(nb, device=dev) % (k // 64)) % force_p == 0)
    size = torch.where(box_raw, 8192, 6208 + 128 * nraw).to(torch.int64)
    off = torch.zeros(nb + 1, dtype=torch.int64, device=dev)
    off[1:] = torch.cumsum(size, 0)
    ridx = torch.cumsum(row_raw.to(torch.int32), -1) - row_raw.to(torch.int32)
    hdr = torch.where(row_raw, 0xC0 + ridx, c7 if fmt == 1 else base)
    keep = (~row_raw)[:, :, None]
    fi = _bkz_frag_index(dev).reshape(-1)
    if fmt == 1:  # BKZ2b: the BF16 low bytes; nibble bits 0-2 gA, 3 sB, 4-6 gB, 7 sA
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
    assert int(off[-1]) < 2 ** 31, "bkz: int32 box offsets overflow"
    pad = torch.zeros(16384, dtype=torch.uint8, device=dev)  # stage 0 is fetched at its raw-box size: stay in bounds
    return torch.cat([t[mask], pad]).contiguous(), off.to(torch.int32).contiguous()


def bkz_stage_major(buf: torch.Tensor, off: torch.Tensor, n: int, k: int, kc: int, sp: int, g: int = 1):
    """The first n rows' BKZ2 boxes reordered stage-major for (KC, SP) in groups of g stages: chunk (CTA c = rt SP + ks,
    stage group i // g) = its stages' KC boxes in order, chunks in (i // g, c) order, so the CTAs sweep one window of
    the buffer. Returns (buffer padded by 16 KB, int32 tables [CTAs][ceil(NSA / SP) (KC + 1)]: per stage the KC box
    starts and the stage end, first-box offsets int32 [CTAs] on the CPU)."""
    kt, nt = k // 64, n // 64
    nsa = kt // kc
    nsm = -(-nsa // sp)
    off_l = off.to(torch.int64).cpu()
    order, slots = [], []
    for i0 in range(0, nsm, g):
        for rt in range(nt):
            for ks in range(sp):
                st0 = ks * nsa // sp
                for i in range(i0, min(i0 + g, (ks + 1) * nsa // sp - st0)):
                    for j in range(kc):
                        order.append(rt * kt + (st0 + i) * kc + j)
                        slots.append((rt * sp + ks) * nsm * (kc + 1) + i * (kc + 1) + j)
    order = torch.tensor(order, dtype=torch.int64)
    slots = torch.tensor(slots, dtype=torch.int64)
    size = off_l[order + 1] - off_l[order]
    start = torch.cumsum(size, 0) - size
    tbl = torch.zeros(nt * sp * nsm * (kc + 1), dtype=torch.int64)
    tbl[slots] = start
    last = (slots % (kc + 1)) == kc - 1  # each stage's last box: its end is the stage end
    tbl[slots[last] + 1] = start[last] + size[last]
    tbl = tbl.view(nt * sp, nsm * (kc + 1))
    dev = buf.device
    size_d, start_d = size.to(dev), start.to(dev)
    total = int(size.sum())
    src = (torch.repeat_interleave(off_l[order].to(dev) - start_d, size_d, output_size=total)
           + torch.arange(total, device=dev))
    out = torch.cat([buf[src], torch.zeros(16384, dtype=torch.uint8, device=dev)]).contiguous()
    assert int(tbl.max()) < 2 ** 31
    return out, tbl.to(torch.int32).to(dev).contiguous(), tbl[:, 0].to(torch.int32).contiguous()


def bkz_first(off_cpu: torch.Tensor, n: int, k: int, kc: int, sp: int) -> torch.Tensor:
    """Each bkz CTA's first-box byte offset (CTA rt SP + ks: tile rt, k rank ks), int32 on the CPU."""
    kt = k // 64
    nsa = kt // kc
    idx = [rt * kt + (ks * nsa // sp) * kc for rt in range(n // 64) for ks in range(sp)]
    return off_cpu[idx].to(torch.int32).contiguous()


def _qsk_pack(w, bn):
    """[N/BN][K/64][BN rows][64 k] boxes, each row's 16-byte chunks XOR-swizzled by (row % 8) (the TMA SWIZZLE_128B image)."""
    n, k = w.shape
    v = w.view(n // bn, bn, k // 64, 8, 8).permute(0, 2, 1, 3, 4)  # [nt][stage][row][chunk][8]
    i = torch.arange(bn, device=w.device).view(bn, 1)
    src = torch.arange(8, device=w.device).view(1, 8) ^ (i % 8)  # destination chunk p holds source chunk p ^ (row % 8)
    return torch.gather(v, 3, src.view(1, 1, bn, 8, 1).expand(v.shape)).contiguous().view(-1)


def router_pack_z(hi, lob):
    """3-byte router pair (hi' BF16, lo byte) -> z rows of 20560 B: A = sign | hi' mantissa, lo, 4-bit exponent codes
    below each 128-weight chunk's maximum (15 = escape), chunk bases, 4 escape slots (k << 16 | hi'); None if a row has
    more than 4 escapes. Lossless: hi' and lo are rebuilt bit-exactly."""
    n, k = hi.shape
    u = hi.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e = (u >> 7) & 0xFF
    a = ((u >> 15) << 7) | (u & 0x7F)
    base = e.view(n, k // 128, 128).amax(-1)
    code = base.repeat_interleave(128, dim=1) - e
    esc = code > 14
    if int(esc.sum(1).max()) > 4:
        return None
    code = torch.where(esc, torch.full_like(code, 15), code)
    nib = code[:, 0::2] | (code[:, 1::2] << 4)
    slots = torch.full((n, 4), -1, dtype=torch.int64, device=hi.device)
    r, c = esc.nonzero(as_tuple=True)
    if r.numel():
        rank = torch.zeros_like(r)
        for i in range(1, r.numel()):  # escapes are rare (a handful per call): rank within the row
            rank[i] = rank[i - 1] + 1 if int(r[i]) == int(r[i - 1]) else 0
        slots[r, rank] = (c.to(torch.int64) << 16) | u[r, c].to(torch.int64)
    slots = torch.where(slots >= 2 ** 31, slots - 2 ** 32, slots).to(torch.int32).contiguous().view(torch.uint8).view(n, 16)
    row = torch.cat([a.to(torch.uint8), lob.contiguous(), nib.to(torch.uint8), base.to(torch.uint8), slots], dim=1)
    assert row.shape[1] == 20560
    return row.contiguous().view(-1)


def router_pack_z2(hi, lob):
    """3-byte router pair -> z2 rows of 20528 B: [48 B: row base exponent, 11 escape slots (k << 16 | hi'), empty =
    0xffffffff][per thread t: A bytes of weights 8t..8t+7, their lo bytes][per thread: 8 x 4-bit exponent codes].
    None if a row has more than 11 escapes. Lossless: hi' and lo are rebuilt bit-exactly."""
    n, k = hi.shape
    u = hi.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e = (u >> 7) & 0xFF
    a = ((u >> 15) << 7) | (u & 0x7F)
    base = e.amax(1, keepdim=True)
    code = base - e
    esc = code > 14
    if int(esc.sum(1).max()) > 11:
        return None
    code = torch.where(esc, torch.full_like(code, 15), code)
    hdr = torch.full((n, 12), -1, dtype=torch.int64, device=hi.device)
    hdr[:, 0] = base[:, 0].to(torch.int64)
    r, c = esc.nonzero(as_tuple=True)
    for i in range(r.numel()):
        rr = int(r[i])
        j = 1 + int((hdr[rr, 1:] != -1).sum())
        hdr[rr, j] = (int(c[i]) << 16) | int(u[rr, c[i]])
    hdr = torch.where(hdr >= 2 ** 31, hdr - 2 ** 32, hdr).to(torch.int32).contiguous().view(torch.uint8).view(n, 48)
    al = torch.cat([a.view(n, k // 8, 8), lob.to(torch.int32).view(n, k // 8, 8)], dim=2).reshape(n, k * 2)
    cv = code.view(n, k // 8, 8)
    nib = (cv[..., 0::2] | (cv[..., 1::2] << 4)).reshape(n, k // 2)
    row = torch.cat([hdr, al.to(torch.uint8), nib.to(torch.uint8)], dim=1)
    assert row.shape[1] == 20528
    return row.contiguous().view(-1)


def _bkz_case(name, layer):
    def run(x, state):
        out = torch.empty((x.shape[0], NK[layer][0]), dtype=torch.bfloat16, device=x.device)
        w, off, first = state.get(f"pc_{name}") or state[f"pc_{layer}"]
        getattr(_pc_ext, name)(w, off, first, x, out)
        return out
    return run


def _router_w(name, key):
    def run(x, state):
        out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
        getattr(_pc_ext, name)(state[key], x, out)
        return out
    return run


def _router_rz(name, m):
    def run(x, state):
        out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
        tcn = state["rz_tcnt"][4096 + 128 * min(RZ_SPLIT[m], 31):]
        getattr(_pc_ext, name)(state["router_rzp"], x, out, state["rz_cnt"], state["rz_ws"], tcn)
        return out
    return run


def _o_case(name):
    def run(x, state):
        out = torch.empty((x.shape[0], 8192), dtype=torch.bfloat16, device=x.device)
        getattr(_pc_ext, name)(state["o_bk"], x, out)
        return out
    return run


def _qsk_case(x, state):
    out = torch.empty((256, 2304), dtype=torch.bfloat16, device=x.device)
    _pc_ext.qkv_gate_m256(x, state["qsk_w256"], out, state["qsk_ws256"], state["qsk_cnt256"], state["qsk_tst"])
    return out


_OWN = {
    ("qkv_gate", 1): _bkz_case("qkv_gate_m1", "qkv_gate"), ("qkv_gate", 8): _bkz_case("qkv_gate_m8", "qkv_gate"),
    ("qkv_gate", 16): _bkz_case("qkv_gate_m16", "qkv_gate"), ("qkv_gate", 32): _bkz_case("qkv_gate_m32", "qkv_gate"),
    ("qkv_gate", 256): _qsk_case,
    ("pooler", 1): _bkz_case("pooler_m1", "pooler"), ("pooler", 8): _bkz_case("pooler_m8", "pooler"),
    ("pooler", 16): _bkz_case("pooler_m16", "pooler"), ("pooler", 32): _bkz_case("pooler_m32", "pooler"),
    ("unpooler", 16): _bkz_case("unpooler_m16", "unpooler"), ("unpooler", 32): _bkz_case("unpooler_m32", "unpooler"),
    ("router", 1): _router_w("router_m1", ROUTER1_KEY), ("router", 8): _router_w("router_m8", "router_h8"),
    ("router", 16): _router_w("router_m16", "router_h8"),
    ("router", 32): _router_rz("router_m32", 32), ("router", 128): _router_rz("router_m128", 128),
    ("router", 256): _router_rz("router_m256", 256),
    ("o", 16): _o_case("o_m16"), ("o", 32): _o_case("o_m32"),
}
for _l in BKM128:  # unpooler / pooler m 128 on the compressed-W bkm / bkn kernels (BKZ2b row-tile boxes)
    _OWN[(_l, 128)] = _bkz_case(f"{_l}_m128", _l)

# compile options per CuTe DSL case (unpooler m 8: --opt-level 2 + register-usage-level 10, paired 6x on our SXM)
_JY_OPTS = {("unpooler", 8): "--opt-level 2 --ptxas-options '--register-usage-level=10'"}


def _jy_build(layer, m, weight, n, k):
    builder, opts = _CASE_BUILDERS[(layer, m)], _JY_OPTS.get((layer, m))
    if opts is None:
        return builder(weight, m=m, n=n, k=k)
    orig = cute.compile

    def comp(*a, **kw):
        kw.setdefault("options", opts)
        return orig(*a, **kw)
    cute.compile = comp
    try:
        return builder(weight, m=m, n=n, k=k)
    finally:
        cute.compile = orig


def prepare(weights):
    _pc_module()
    dev = weights["router"].device
    state = {name: w.contiguous() for name, w in weights.items()}
    own_ok = {}
    # bkz: qkv_gate (BKZ2b, CTA-contiguous boxes + first-box offsets), pooler / unpooler (BKZ2, stage-major + tables)
    for layer, fmt, n, k, kc, sp, sm in (("qkv_gate", 1, 2304, 8192, 2, 3, False), ("pooler", 0, 4096, 8192, 2, 2, True),
                                          ("unpooler", 0, 8192, 4096, 2, 1, True)):
        buf, off = bkz_encode(state[layer], fmt)
        own_ok[layer] = buf.numel() <= BKZ_FALLBACK_RATIO * state[layer].numel() * 2
        if sm:
            state[f"pc_{layer}"] = bkz_stage_major(buf, off, n, k, kc, sp, 1)
        else:
            state[f"pc_{layer}"] = (buf, off, bkz_first(off.cpu(), n, k, kc, sp))
        for (lay, m), p in RAW_P.items():  # per-case mixed encodings: every P-th k box of a row tile stored raw
            if lay == layer:
                b2, o2 = bkz_encode(state[layer], fmt, p)
                state[f"pc_{layer}_m{m}"] = (bkz_stage_major(b2, o2, n, k, kc, sp, 1) if sm else
                                             (b2, o2, bkz_first(o2.cpu(), n, k, kc, sp)))
    if BKM128:  # BKZ2b row-tile-major boxes + each CTA's first-box offsets (bkm: (p, ks) both row tiles; bkn: (rt, ks))
        for layer, name, rows in (("unpooler", "unpooler_m128", 128), ("pooler", "pooler_m128", 64)):
            if layer not in BKM128:
                continue
            n, k = NK[layer]
            kt = k // 64
            buf, off = bkz_encode(state[layer], 1)
            oc = off.cpu().to(torch.int64)
            if rows == 128:
                idx = [t for p in range(n // 128) for ks in range(2)
                       for t in ((2 * p) * kt + ks * kt // 2, (2 * p + 1) * kt + ks * kt // 2)]
            else:
                idx = [rt * kt + ks * kt // 2 for rt in range(n // 64) for ks in range(2)]
            state[f"pc_{name}"] = (buf, off, oc[idx].to(torch.int32).contiguous())
    # router: 3-byte weights (m 1: row-major, m 8 / 16: rk8 fragments), BF16 hi + lo boxes for rz (m 32 / 128 / 256)
    router = state["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    enc = router_encode8(router)
    own_ok["router8"] = enc is not None
    if enc is not None:
        state["router_h8"] = pack_rk8(*enc)
        if ROUTER1_KEY in ("router_r8z", "router_r8z2"):
            z = (router_pack_z if ROUTER1_KEY == "router_r8z" else router_pack_z2)(*enc)
            own_ok["router8"] = z is not None
            if z is not None:
                state[ROUTER1_KEY] = z
        state["router_r8"] = torch.cat([enc[0].contiguous().view(torch.uint8).view(enc[0].shape[0], -1), enc[1]],
                                       dim=1).contiguous().view(-1)
    state["router_rzp"] = pack_rz(hi, lo)
    state["rz_cnt"] = torch.zeros(2, dtype=torch.int32, device=dev)
    state["rz_ws"] = torch.zeros(RZ_WS_ELEMS, dtype=torch.float32, device=dev)
    state["rz_tcnt"] = torch.zeros(RZ_TCNT, dtype=torch.int32, device=dev)
    # o m 16 / 32: contiguous pre-swizzled boxes; qkv m 256: per-tile packed boxes, split-K workspace, counters
    state["o_bk"] = pack_bk(state["o"])
    state["qsk_w256"] = _qsk_pack(state["qkv_gate"], 144)
    state["qsk_ws256"] = torch.zeros(16 << 20, dtype=torch.uint8, device=dev)
    state["qsk_cnt256"] = torch.zeros(1024, dtype=torch.int32, device=dev)
    state["qsk_tst"] = torch.zeros(4096, dtype=torch.int64, device=dev)
    state["pc_ok"] = own_ok
    # Junyi's CuTe DSL cases
    runners = {}
    with torch.cuda.device(dev):
        for layer, m in _JY_CASES:
            n, k = _CASE_SHAPES[(layer, m)]
            runners[(layer, m, n, k)] = _jy_build(layer, m, weights[layer].contiguous(), n, k)
        torch.cuda.current_stream().synchronize()
    state["jy_runners"] = runners
    # every own case once on a synthetic input (attributes set, a bad config fails here, not in a timed call)
    for (layer, m) in _OWN:
        x = torch.ones((m, NK[layer][1]), dtype=torch.bfloat16, device=dev)
        _route(layer, m, x, state)
    torch.cuda.synchronize()
    return state


def _usable(layer, m, state):
    ok = state["pc_ok"]
    if layer == "router":
        return m > 16 or ok["router8"]
    return ok.get(layer, True)


def _route(layer, m, x, state):
    f = _OWN.get((layer, m))
    if f is not None and _usable(layer, m, state):
        return f(x, state)
    return None


def _fallback(x, layer, n, state):
    """Every non-scored shape (the tests' other m, strided / odd inputs): cuBLAS through torch."""
    if layer == "router":
        return F.linear(x.float(), state["router"][:n])
    return F.linear(x, state[layer][:n])


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer, n = cfg["layer"], cfg["n"]
    m = x.shape[0]
    if x.dim() == 2 and x.dtype == torch.bfloat16 and layer in NK and x.shape[1] == NK[layer][1]:
        xc = x.contiguous()
        if n == NK[layer][0]:
            out = _route(layer, m, xc, state)
            if out is not None:
                return out
        r = state["jy_runners"].get((layer, m, n, x.shape[1]))
        if r is not None:
            return r(xc)
    return _fallback(x, layer, n, state)
