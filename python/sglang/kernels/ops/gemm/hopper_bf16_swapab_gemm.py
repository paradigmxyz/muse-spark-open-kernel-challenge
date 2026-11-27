import logging
from functools import cache
from typing import Dict, List, NamedTuple, Optional, Tuple
import torch
logger = logging.getLogger(__name__)
_BK = 64
_SMEM_BUDGET = 220 * 1024
_MAX_STAGES = 8
_MAX_M = 256
class Plan(NamedTuple):
    bm: int
    tn: int
    splits: int
def token_tile(m: int, bm: int) -> int:
    if m <= 8 and bm == 128:
        return 8
    return min(_MAX_M, -(-m // 16) * 16)
_TUNED_PLANS: Dict[
    Tuple[int, int], Tuple[Tuple[int, Optional[Tuple[int, int]]], ...]
] = {
    (2304, 8192): ((8, (128, 5)), (24, (64, 6)), (32, (128, 5)), (240, (64, 3))),
    (8192, 1024): ((256, (64, 1)),),
    (4096, 8192): ((8, (128, 3)), (256, (64, 2))),
    (8192, 4096): ((8, (128, 2)), (256, (64, 1))),
    (1024, 4096): ((8, (128, 6)), (32, (64, 6)), (128, (64, 4)), (240, (64, 3))),
    (512, 8192): ((128, (64, 6)),),
    (1280, 8192): ((8, (128, 8)), (16, (128, 6)), (32, (64, 5)), (64, (64, 5)), (192, (64, 4))),
    (7168, 8192): ((32, (128, 2)), (240, (64, 1))),
    (8192, 3584): ((32, (128, 2)), (256, (64, 1))),
    (2048, 8192): ((32, (128, 6)), (128, (64, 3)), (224, (64, 2))),
    (8192, 5120): ((32, (128, 2)), (128, (64, 1))),
}
def select_plan(m: int, n: int, k: int) -> Optional[Plan]:
    ranges = _TUNED_PLANS.get((n, k))
    if ranges is None or not 1 <= m <= _MAX_M:
        return None
    for max_m, choice in ranges:
        if m <= max_m:
            if choice is None:
                return None
            bm, splits = choice
            return Plan(bm, token_tile(m, bm), splits)
    return None
@cache
def _is_tuned_device(device_index: int) -> bool:
    props = torch.cuda.get_device_properties(device_index)
    return (props.major, props.minor) == (9, 0) and props.multi_processor_count >= 132
def shape_plans(n: int, k: int) -> List[Plan]:
    plans = {select_plan(m, n, k) for m in range(1, _MAX_M + 1)}
    return sorted(p for p in plans if p is not None)
def precompile(n: int, k: int, out_f32: bool = False) -> None:
    for plan in shape_plans(n, k):
        _compile(n, k, plan, out_f32)
def use_hopper_bf16_swapab_gemm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if x.dim() != 2 or weight.dim() != 2:
        return False
    m, k = x.shape
    n = weight.shape[0]
    return (
        select_plan(m, n, k) is not None
        and weight.shape[1] == k
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and _is_tuned_device(x.device.index)
    )
def hopper_bf16_swapab_gemm(
    x: torch.Tensor, weight: torch.Tensor, plan: Optional[Plan] = None, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    m, k = x.shape
    n = weight.shape[0]
    if plan is None:
        plan = select_plan(m, n, k)
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    if m:
        out_f32 = out_dtype == torch.float32
        if (n, k, out_f32) not in _seen_shapes:
            logger.info(
                "Hopper swap-AB BF16 GEMM engaged (M=%d N=%d K=%d, %s)",
                m,
                    n,
                    k,
                    plan,
                )
            _seen_shapes.add((n, k, out_f32))
            precompile(n, k, out_f32)
        _compile(n, k, plan, out_dtype == torch.float32)(weight, x, out)
    return out
_seen_shapes = set()
def check_plan(n: int, k: int, plan: Plan) -> None:
    bm, tn, splits = plan
    if bm not in (64, 128) or n % bm:
        raise ValueError(f"bm {bm} must be 64 or 128 and divide N {n}")
    if tn % 8 or not 8 <= tn <= 256 or (bm == 64 and tn % 16):
        raise ValueError(f"tn {tn}: a multiple of 8 (16 at bm 64) in [8, 256]")
    if k % _BK or not 1 <= splits <= min(8, k // _BK):
        raise ValueError(f"K {k} must be a multiple of {_BK} with 1 <= splits <= 8")
@cache
def _compile(n: int, k: int, plan: Plan, out_f32: bool = False):
    import cutlass
    import cutlass.cute as cute
    from sglang.kernels.jit.utils import is_arch_support_pdl
    check_plan(n, k, plan)
    kernel = _kernel_type()(n, k, *plan, use_pdl=is_arch_support_pdl(), out_f32=out_f32)
    w = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (n, k), stride_order=(1, 0), assumed_align=16
    )
    x = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int(), k), stride_order=(1, 0), assumed_align=16
    )
    out = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32 if out_f32 else cutlass.BFloat16, (cute.sym_int(), n), stride_order=(1, 0), assumed_align=16
    )
    fn = cute.compile(
        kernel,
        w,
        x,
        out,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    logger.debug("Compiled Hopper swap-AB BF16 GEMM N=%d K=%d plan=%s", n, k, plan)
    return fn
@cache
def _kernel_type():
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.hopper_helpers as sm90_utils
    from cutlass import Float32, Int32, const_expr
    class SwapABGemm:
        def __init__(self, n, k, bm, tn, splits, use_pdl, out_f32=False):
            self.out_f32 = out_f32
            self.n, self.k = n, k
            self.use_pdl = use_pdl
            self.bm, self.tn, self.splits = bm, tn, splits
            self.nt = n // bm
            self.kt = k // _BK
            self.tile = (bm, tn, _BK)
            if bm == 128:
                self.atom_layout, self.tiler = (2, 1, 1), (64, tn)
            else:
                self.atom_layout, self.tiler = (1, 2, 1), (64, tn // 2)
            total = bm * tn
            self.chunk = -(-total // (8 * splits)) * 8
            assert self.chunk * (splits - 1) < total <= self.chunk * splits, (
                bm,
                tn,
                splits,
            )
            red_bytes = splits * self.chunk * 4 if splits > 1 else 0
            stage_bytes = (bm + tn) * _BK * 2
            self.alias = (_SMEM_BUDGET - red_bytes - 2048) // stage_bytes < _MAX_STAGES
            own_red = 0 if self.alias else red_bytes
            self.red_floats = max(own_red // 4, 4)
            self.stages = min(
                _MAX_STAGES, (_SMEM_BUDGET - own_red - 2048) // stage_bytes
            )
            assert self.stages >= 2, (bm, tn, splits)
            self.a_bytes = self.stages * bm * _BK * 2
            self.stmatrix_epi = splits == 1 and bm == 64 and tn % 32 == 0
            self.epi_pitch = bm + 8
            self.ld = bm + 4
            stage_need = tn * self.ld * 4 if splits == 1 else red_bytes - own_red
            self.buf_bytes = max(self.stages * stage_bytes, stage_need)
            assert self.buf_bytes + own_red + 2048 <= 227 * 1024, (bm, tn, splits)
        @cute.jit
        def __call__(
            self,
            mW: cute.Tensor,
            mX: cute.Tensor,
            mOut: cute.Tensor,
            stream: cuda.CUstream,
        ):
            bf16 = cutlass.BFloat16
            a_layout = utils.LayoutEnum.from_tensor(mW)
            b_layout = utils.LayoutEnum.from_tensor(mX)
            tiled_mma = sm90_utils.make_trivial_tiled_mma(
                bf16,
                bf16,
                a_layout.sm90_mma_major_mode(),
                b_layout.sm90_mma_major_mode(),
                Float32,
                self.atom_layout,
                tiler_mn=self.tiler,
            )
            a_staged = sm90_utils.make_smem_layout_a(
                a_layout, self.tile, bf16, self.stages
            )
            b_staged = sm90_utils.make_smem_layout_b(
                b_layout, self.tile, bf16, self.stages
            )
            op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
            tma_a, tA = cute.nvgpu.cpasync.make_tiled_tma_atom(
                op, mW, cute.slice_(a_staged, (None, None, 0)), (self.bm, _BK)
            )
            tma_b, tB = cute.nvgpu.cpasync.make_tiled_tma_atom(
                op, mX, cute.slice_(b_staged, (None, None, 0)), (self.tn, _BK)
            )
            @cute.struct
            class SharedStorage:
                mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
                rbar: cute.struct.MemRange[cutlass.Int64, 1]
                red: cute.struct.Align[
                    cute.struct.MemRange[Float32, self.red_floats], 128
                ]
                buf: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint8, self.buf_bytes], 1024
                ]
            self.shared_storage = SharedStorage
            m = mX.shape[0]
            self.kernel(
                tma_a, tA, tma_b, tB, mOut, tiled_mma, a_staged, b_staged, m
            ).launch(
                grid=(self.splits, self.nt, (m + self.tn - 1) // self.tn),
                block=[384, 1, 1],
                cluster=(self.splits, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        @cute.jit
        def store8(self, mOut: cute.Tensor, tok, col, v):
            gaddr = cutlass.Int64(
                (mOut.iterator + cute.crd2idx((tok, col), mOut.layout)).toint()
            )
            if const_expr(self.out_f32):
                cute.arch.inline_ptx(
                    "st.global.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                    read_only_args=[gaddr, v[0], v[1], v[2], v[3]],
                )
                cute.arch.inline_ptx(
                    "st.global.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                    read_only_args=[gaddr + 16, v[4], v[5], v[6], v[7]],
                )
                return
            pk = []
            for j in cutlass.range_constexpr(4):
                pk.append(
                    cute.arch.inline_ptx(
                        "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
                        write_only_types=[Int32],
                        read_only_args=[v[2 * j + 1], v[2 * j]],
                    )
                )
            gaddr = cutlass.Int64(
                (mOut.iterator + cute.crd2idx((tok, col), mOut.layout)).toint()
            )
            cute.arch.inline_ptx(
                "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                read_only_args=[gaddr, pk[0], pk[1], pk[2], pk[3]],
            )
        @cute.jit
        def lds8(self, addr):
            lo = cute.arch.inline_ptx(
                "ld.shared.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Float32] * 4,
                read_only_args=[addr],
            )
            hi = cute.arch.inline_ptx(
                "ld.shared.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                write_only_types=[Float32] * 4,
                read_only_args=[addr + 16],
            )
            return [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
        @cute.kernel
        def kernel(
            self,
            tma_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_b: cute.CopyAtom,
            mB: cute.Tensor,
            mOut: cute.Tensor,
            tiled_mma: cute.TiledMma,
            a_staged: cute.ComposedLayout,
            b_staged: cute.ComposedLayout,
            m: Int32,
        ):
            S = self.splits
            BR = self.bm
            TN = self.tn
            CHUNK = self.chunk
            tidx, _, _ = cute.arch.thread_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            _, nt, mt = cute.arch.block_idx()
            split = Int32(0)
            if const_expr(S > 1):
                split = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            if warp == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_a)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b)
            storage = utils.SmemAllocator().allocate(self.shared_storage)
            base = storage.buf.data_ptr()
            sA = cute.make_tensor(
                cute.recast_ptr(base, a_staged.inner, dtype=cutlass.BFloat16),
                a_staged.outer,
            )
            sB = cute.make_tensor(
                cute.recast_ptr(
                    base + self.a_bytes, b_staged.inner, dtype=cutlass.BFloat16
                ),
                b_staged.outer,
            )
            rbar = storage.rbar.data_ptr()
            red_ptr = storage.red.data_ptr()
            if const_expr(self.alias):
                red_ptr = cute.recast_ptr(base, dtype=Float32)
            red_base = Int32(red_ptr.toint())
            own = Int32(CHUNK)
            if const_expr(S > 1):
                if split == S - 1:
                    own = Int32(BR * TN - (S - 1) * CHUNK)
                if tidx == 32:
                    cute.arch.mbarrier_init(rbar, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(rbar, S * own * 4)
            tx = cute.size_in_bytes(
                cutlass.BFloat16, cute.slice_(a_staged, (None, None, 0))
            ) + cute.size_in_bytes(
                cutlass.BFloat16, cute.slice_(b_staged, (None, None, 0))
            )
            pipe = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.mbar.data_ptr(),
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                tx_count=tx,
                defer_sync=True,
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            k0 = split * self.kt // S
            k1 = (split + 1) * self.kt // S
            if warp < 4:
                cute.arch.setmaxregister_decrease(40)
                if warp == 0:
                    gA = cute.local_tile(mA, (BR, _BK), (nt, None))
                    gB = cute.local_tile(mB, (TN, _BK), (mt, None))
                    tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(
                        tma_a,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sA, 0, 2),
                        cute.group_modes(gA, 0, 2),
                    )
                    tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
                        tma_b,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sB, 0, 2),
                        cute.group_modes(gB, 0, 2),
                    )
                    state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.stages
                    )
                    pol_w = cute.arch.inline_ptx(
                        "createpolicy.fractional.L2::evict_first.b64 {$w0}, 1.0;",
                        write_only_types=[cutlass.Int64],
                        read_only_args=[],
                    )
                    kfirst = k0
                    if const_expr(self.use_pdl):
                        npre = k1 - k0
                        if npre > self.stages:
                            npre = Int32(self.stages)
                        for i in cutlass.range(npre, unroll=1):
                            pipe.producer_acquire(state)
                            cute.copy(
                                tma_a,
                                tAgA[(None, k0 + i)],
                                tAsA[(None, state.index)],
                                tma_bar_ptr=pipe.producer_get_barrier(state),
                                cache_policy=pol_w,
                            )
                            state.advance()
                        cute.arch.griddepcontrol_wait()
                        bstate = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer, self.stages
                        )
                        for i in cutlass.range(npre, unroll=1):
                            cute.copy(
                                tma_b,
                                tBgB[(None, k0 + i)],
                                tBsB[(None, bstate.index)],
                                tma_bar_ptr=pipe.producer_get_barrier(bstate),
                            )
                            bstate.advance()
                        kfirst = k0 + npre
                    for kk in cutlass.range(kfirst, k1, unroll=1):
                        pipe.producer_acquire(state)
                        bar = pipe.producer_get_barrier(state)
                        cute.copy(
                            tma_a,
                            tAgA[(None, kk)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=pol_w,
                        )
                        cute.copy(
                            tma_b,
                            tBgB[(None, kk)],
                            tBsB[(None, state.index)],
                            tma_bar_ptr=bar,
                        )
                        pipe.producer_commit(state)
                        state.advance()
                if const_expr(S > 1):
                    cute.arch.cluster_arrive_relaxed()
            else:
                cute.arch.setmaxregister_increase(232)
                if const_expr(S > 1 and not self.alias):
                    cute.arch.cluster_arrive_relaxed()
                ctid = tidx - 128
                wgi = cute.arch.make_warp_uniform(ctid // 128)
                wg_mma = tiled_mma.get_slice(wgi * 128)
                tCcC = tiled_mma.get_slice(ctid).partition_C(
                    cute.make_identity_tensor((BR, TN))
                )
                tCrA = tiled_mma.make_fragment_A(wg_mma.partition_A(sA))
                tCrB = tiled_mma.make_fragment_B(wg_mma.partition_B(sB))
                acc = cute.make_rmem_tensor(tCcC.shape, Float32)
                acc.fill(0.0)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
                read = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.stages
                )
                release = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.stages
                )
                for kk in cutlass.range(k1 - k0, unroll=1):
                    pipe.consumer_wait(read)
                    cute.nvgpu.warpgroup.fence()
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        cute.gemm(
                            tiled_mma,
                            acc,
                            tCrA[(None, None, kb, read.index)],
                            tCrB[(None, None, kb, read.index)],
                            acc,
                        )
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(1)
                    if kk > 0:
                        pipe.consumer_release(release)
                        release.advance()
                    read.advance()
                cute.nvgpu.warpgroup.wait_group(0)
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                    cute.arch.griddepcontrol_wait()
                if const_expr(S > 1):
                    if const_expr(self.alias):
                        cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                    rb_local = rbar
                    for i in cutlass.range_constexpr(cute.size(acc)):
                        flat = tCcC[i][1] * BR + tCcC[i][0]
                        owner = flat // CHUNK
                        off = split * CHUNK + (flat - owner * CHUNK)
                        raddr = Int32(
                            cute.arch.map_dsmem_ptr(red_ptr + off, owner).toint()
                        )
                        rb = Int32(cute.arch.map_dsmem_ptr(rb_local, owner).toint())
                        cute.arch.inline_ptx(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32 [{$r0}], {$r1}, [{$r2}];",
                            read_only_args=[raddr, acc[i], rb],
                        )
                    cute.arch.mbarrier_wait(rbar, 0)
                    for g in cutlass.range(ctid, own // 8, 256, unroll=1):
                        o8 = g * 8
                        v = self.lds8(red_base + o8 * 4)
                        for p in cutlass.range_constexpr(1, S):
                            w = self.lds8(red_base + (p * CHUNK + o8) * 4)
                            for j in cutlass.range_constexpr(8):
                                v[j] = v[j] + w[j]
                        flat = split * CHUNK + o8
                        tok = mt * TN + flat // BR
                        if tok < m:
                            self.store8(mOut, tok, nt * BR + flat % BR, v)
                elif const_expr(self.stmatrix_epi):
                    PITCH = self.epi_pitch
                    NG = TN // 16
                    wi = cute.arch.make_warp_uniform((ctid % 128) // 32)
                    lane = tidx % 32
                    row0 = 16 * wi
                    tb = wgi * (TN // 2)
                    cute.arch.barrier(barrier_id=1, number_of_threads=256)
                    stg = Int32(base.toint())
                    q = lane // 8
                    lane_addr = (
                        stg
                        + ((tb + 8 * (q // 2) + lane % 8) * PITCH + row0 + 8 * (q % 2))
                        * 2
                    )
                    for p in cutlass.range_constexpr(NG // 2):
                        regs = []
                        for j in cutlass.range_constexpr(4):
                            r = cute.arch.inline_ptx(
                                "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
                                write_only_types=[Int32],
                                read_only_args=[
                                    acc[8 * p + 2 * j + 1],
                                    acc[8 * p + 2 * j],
                                ],
                            )
                            regs.append(r)
                        cute.arch.inline_ptx(
                            "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                            read_only_args=[
                                lane_addr + 16 * p * PITCH * 2,
                                regs[0],
                                regs[1],
                                regs[2],
                                regs[3],
                            ],
                        )
                    cute.arch.barrier(barrier_id=1, number_of_threads=256)
                    CH = BR // 8
                    for g in cutlass.range(ctid, TN * CH, 256, unroll=1):
                        tl = g // CH
                        ch = g % CH
                        tok = mt * TN + tl
                        if tok < m:
                            v = cute.arch.inline_ptx(
                                "ld.shared.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                                write_only_types=[Int32] * 4,
                                read_only_args=[stg + (tl * PITCH + ch * 8) * 2],
                            )
                            gaddr = cutlass.Int64(
                                (
                                    mOut.iterator
                                    + cute.crd2idx((tok, nt * BR + ch * 8), mOut.layout)
                                ).toint()
                            )
                            cute.arch.inline_ptx(
                                "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                                read_only_args=[gaddr, v[0], v[1], v[2], v[3]],
                            )
                else:
                    LD = self.ld
                    part = cute.make_tensor(
                        cute.recast_ptr(base, dtype=Float32),
                        cute.make_layout((BR, TN), stride=(1, LD)),
                    )
                    cute.arch.barrier(barrier_id=1, number_of_threads=256)
                    for i in cutlass.range_constexpr(cute.size(acc)):
                        part[tCcC[i]] = acc[i]
                    cute.arch.barrier(barrier_id=1, number_of_threads=256)
                    stg = Int32(base.toint())
                    CH = BR // 8
                    for g in cutlass.range(ctid, TN * CH, 256, unroll=1):
                        tl = g // CH
                        ch = g % CH
                        tok = mt * TN + tl
                        if tok < m:
                            v = self.lds8(stg + (tl * LD + ch * 8) * 4)
                            self.store8(mOut, tok, nt * BR + ch * 8, v)
    return SwapABGemm
