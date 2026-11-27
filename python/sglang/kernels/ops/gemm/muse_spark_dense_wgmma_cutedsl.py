"""CuTe DSL BF16 GEMM for MuseSpark's dense projections on SM90, mid-size m: ``out[m, n] = x[m, K] @ w[n, K]^T``.

Swap-AB with the weight as the A operand: a CTA owns 64 weight rows and up to 64 tokens (``wgmma.m64n64k16``,
both operands from shared memory), walks all of K in 64-wide tiles and writes its output directly. There is no split
of K across CTAs and no atomic: every output element is one FP32 accumulation chain in k order, rounded once to BF16
(RNE), so the result is the same on every rank and independent of m's tile padding (rows of x past m are zero-filled
by TMA and never stored). The weight is read in place through a 2-D TMA descriptor over the tensor as stored.

The grid is (token tiles, weight row tiles): the token tiles of one weight tile are adjacent, so the second reads
the weight tile from L2 while the first streams it from HBM. One compiled kernel serves every (m, n, K).

Warp roles: warp 0 is the TMA producer; warpgroup 1 runs the wgmma loop and the epilogue.

With PDL the producer issues the first weight tile, then waits for the previous kernel (``griddepcontrol.wait``)
before it loads any x, and triggers its own dependent right after the wait.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

TILE_N = 64  # weight rows per CTA (wgmma M)
TILE_T = 64  # tokens per CTA (wgmma N)
TILE_K = 64
MAX_TOKENS = 128  # two token tiles per weight tile; the dispatch table decides where it is used
THREADS = 256  # warpgroup 0: producer (one warp), warpgroup 1: consumer


@dsl_user_op
def _stg_bf16(ptr, val, *, loc=None, ip=None):
    """Round a float to nearest-even BF16 and store it (2 bytes) at a global address."""
    llvm.inline_asm(
        None,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }",
        "l,f,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


class DenseWgmma:
    def __init__(self, stages, use_pdl):
        self.stages, self.use_pdl = stages, use_pdl
        self.acc_dtype = cutlass.Float32

    @cute.jit
    def __call__(self, mX: cute.Tensor, mW: cute.Tensor, mOut: cute.Tensor, stream: cuda.CUstream):
        row_major = utils.LayoutEnum.ROW_MAJOR
        tile_mnk = (TILE_N, TILE_T, TILE_K)
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            row_major.sm90_mma_major_mode(),
            row_major.sm90_mma_major_mode(),
            self.acc_dtype,
            (1, 1, 1),
            tiler_mn=(TILE_N, TILE_T),
        )
        sw_layout = sm90_utils.make_smem_layout_a(row_major, tile_mnk, cutlass.BFloat16, self.stages)
        sx_layout = sm90_utils.make_smem_layout_b(row_major, tile_mnk, cutlass.BFloat16, self.stages)
        copy_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
        tma_w, tma_w_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(
            copy_op, mW, cute.slice_(sw_layout, (None, None, 0)), (TILE_N, TILE_K)
        )
        tma_x, tma_x_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(
            copy_op, mX, cute.slice_(sx_layout, (None, None, 0)), (TILE_T, TILE_K)
        )

        @cute.struct
        class Shared:
            barriers: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            sW: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sw_layout)], 1024]
            sX: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sx_layout)], 1024]

        self.shared = Shared
        self.kernel(tma_w, tma_w_tensor, tma_x, tma_x_tensor, mOut, tiled_mma, sw_layout, sx_layout).launch(
            grid=[(mX.shape[0] + TILE_T - 1) // TILE_T, mW.shape[0] // TILE_N, 1],
            block=[THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tma_w: cute.CopyAtom,
        mW: cute.Tensor,
        tma_x: cute.CopyAtom,
        mX: cute.Tensor,
        mOut: cute.Tensor,
        tiled_mma: cute.TiledMma,
        sw_layout: cute.ComposedLayout,
        sx_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tok_tile, row_tile, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        m, n = mX.shape[0], mW.shape[0]
        k_tiles = mW.shape[1] // TILE_K

        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_w)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_x)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared)
        tile_bytes = cute.size_in_bytes(
            cutlass.BFloat16, cute.slice_(sw_layout, (None, None, 0))
        ) + cute.size_in_bytes(cutlass.BFloat16, cute.slice_(sx_layout, (None, None, 0)))
        stage_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.barriers.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
            tx_count=tile_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        sW = storage.sW.get_tensor(sw_layout.outer, swizzle=sw_layout.inner)
        sX = storage.sX.get_tensor(sx_layout.outer, swizzle=sx_layout.inner)

        gW = cute.local_tile(mW, (TILE_N, TILE_K), (None, None))  # (64, 64, row tiles, k tiles)
        gX = cute.local_tile(mX, (TILE_T, TILE_K), (None, None))
        tWsW, tWgW = cute.nvgpu.cpasync.tma_partition(
            tma_w, 0, cute.make_layout(1), cute.group_modes(sW, 0, 2), cute.group_modes(gW, 0, 2)
        )
        tXsX, tXgX = cute.nvgpu.cpasync.tma_partition(
            tma_x, 0, cute.make_layout(1), cute.group_modes(sX, 0, 2), cute.group_modes(gX, 0, 2)
        )
        pipeline.pipeline_init_wait(cluster_shape_mn=(1, 1))

        if warp_idx == 0:
            producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            w_src = tWgW[(None, row_tile, None)]
            x_src = tXgX[(None, tok_tile, None)]
            for k_tile in cutlass.range(0, k_tiles, 1, unroll=1):
                stage_pipeline.producer_acquire(producer)
                barrier = stage_pipeline.producer_get_barrier(producer)
                cute.copy(tma_w, w_src[(None, producer.count)], tWsW[(None, producer.index)], tma_bar_ptr=barrier)
                if cutlass.const_expr(self.use_pdl):
                    if k_tile == 0:  # the weight tile is independent of the previous kernel, x is not
                        cute.arch.griddepcontrol_wait()
                        cute.arch.griddepcontrol_launch_dependents()
                cute.copy(tma_x, x_src[(None, producer.count)], tXsX[(None, producer.index)], tma_bar_ptr=barrier)
                stage_pipeline.producer_commit(producer)
                producer.advance()
            stage_pipeline.producer_tail(producer)

        if tidx >= 128:
            thr_mma = tiled_mma.get_slice(0)
            frag_w = tiled_mma.make_fragment_A(thr_mma.partition_A(sW))
            frag_x = tiled_mma.make_fragment_B(thr_mma.partition_B(sX))
            acc = cute.make_rmem_tensor(tiled_mma.partition_shape_C((TILE_N, TILE_T)), self.acc_dtype)
            acc.fill(0.0)
            tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.fence()
            num_k_blocks = cute.size(frag_w, mode=[2])

            read = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            release = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            for k_tile in cutlass.range(0, k_tiles, 1, unroll=1):
                stage_pipeline.consumer_wait(read)
                for k_block in cutlass.range_constexpr(num_k_blocks):
                    coord = (None, None, k_block, read.index)
                    cute.gemm(tiled_mma, acc, frag_w[coord], frag_x[coord], acc)
                cute.nvgpu.warpgroup.commit_group()
                read.advance()
                if k_tile > 0:  # the previous stage's wgmma has retired once this group is the only one left
                    cute.nvgpu.warpgroup.wait_group(1)
                    stage_pipeline.consumer_release(release)
                    release.advance()
            cute.nvgpu.warpgroup.wait_group(0)
            stage_pipeline.consumer_release(release)

            # Accumulator (wgmma D, thread of the warpgroup): value i is row 16 w + lane / 4 + 8 (i / 2 % 2) of
            # the weight tile and token 8 (i / 4) + 2 (lane % 4) + i % 2 of the token tile.
            t = tidx - 128
            warp, lane = t // 32, t % 32
            flat = cute.make_tensor(acc.iterator, cute.make_layout(TILE_T // 8 * 4))
            out_bf16 = cute.recast_ptr(mOut.iterator, dtype=cutlass.BFloat16)
            feature = row_tile * TILE_N + warp * 16 + lane // 4
            token = tok_tile * TILE_T + 2 * (lane % 4)
            for i in cutlass.range_constexpr(TILE_T // 8 * 4):
                tok = token + 8 * (i // 4) + i % 2
                if tok < m:
                    _stg_bf16(out_bf16 + (tok * n + feature + 8 * (i // 2 % 2)), flat[i])
