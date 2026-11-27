# okc: problem=muse_decode_layer
# v39 r13
_Cp=(("muse_decode_layer/dev/v12/v14/src/v38c/pure.py","45a24eea81038b1d04b3672455c8f0e3e3556e819fc446f17f73fb7c1f73123a"),("muse_decode_layer/dev/v12/v14/src/v38c/moe.py","930def19b84c3c009510acaa67598b2c5be645d1b4b2b23cc530904e0ed9032d"),("muse_decode_layer/dev/v12/v14/src/v38c/attention.py","860ebe2be3c39dd79da2054b8e8df3ff57fc429739c8126d6d02a75276c4bd9c"),("muse_decode_layer/dev/v12/v14/src/v38c/router_u3.py","f6e9a883ba1d1fb6a45d268a80a2229dec60bb969d9fe0ee260f8a41f2f79ebe"),("muse_decode_layer/dev/v12/v14/src/v38c/glue.py","3494b76c97d9b183bd79635a1af6d754d040a0953e764ba54c87890c229a1417"),("muse_decode_layer/dev/v12/v14/src/v38c/layer.py","ad18d8dbeb980dac606809fc65e0da0eef44766c010268e7ccc92c8ca5a94107"),)
import math
from typing import Tuple,Type
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive,pipeline_init_wait
from cutlass.cute.runtime import from_dlpack
import cutlass.utils.hopper_helpers as sm90_utils
from typing import Optional
from cutlass.base_dsl import dsl_user_op as qkv_gate_m128_dsl_user_op
from cutlass._mlir.dialects import llvm as qkv_gate_m128_llvm
@qkv_gate_m128_dsl_user_op
def _ju(src,dst,*,loc=None,ip=None):
 qkv_gate_m128_llvm.inline_asm(None,[src.toint(loc=loc,ip=ip).ir_value(loc=loc,ip=ip),dst.toint(loc=loc,ip=ip).ir_value(loc=loc,ip=ip)],'{ .reg .b32 a,b,c,d; ld.shared.v4.b32 {a,b,c,d}, [$0]; st.global.v4.b32 [$1], {a,b,c,d}; }','r,l,~{memory}',has_side_effects=True,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _i6(ptr,phase,*,loc=None,ip=None):
 qkv_gate_m128_llvm.inline_asm(None,[ptr.toint(loc=loc,ip=ip).ir_value(loc=loc,ip=ip),cutlass.Uint32(phase).ir_value(loc=loc,ip=ip)],'{ .reg .pred p; WAIT${:uid}: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT${:uid}; }','r,r,~{memory}',has_side_effects=True,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _sR(value,*,loc=None,ip=None):
 return cutlass.Int32(qkv_gate_m128_llvm.bitcast(cutlass.Int32.mlir_type,value.ir_value(loc=loc,ip=ip),loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _jv(bar,phase,*,loc=None,ip=None):
 qkv_gate_m128_llvm.inline_asm(None,[bar.toint(loc=loc,ip=ip).ir_value(loc=loc,ip=ip),cutlass.Int32(phase).ir_value(loc=loc,ip=ip)],'{ .reg .pred p; WAIT${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra WAIT${:uid}; }','r,r,~{memory}',has_side_effects=True,loc=loc,ip=ip)
class _lS:
 def __init__(self,acc_dtype:type[cutlass.Numeric],tile_shape_mn:tuple[int,int],cluster_shape_mn:tuple[int,int],swizzle_size:int,raster_along_m:bool):
  self.acc_dtype=acc_dtype
  self.cluster_shape_mn=cluster_shape_mn
  self.swizzle_size=swizzle_size
  self.raster_along_m=raster_along_m
  self.mma_inst_shape_mn=None
  self.tile_shape_mnk=(*tile_shape_mn,1)
  self.atom_layout_mnk=(2,1,1)
  self.num_mcast_ctas_a=None
  self.num_mcast_ctas_b=None
  self.is_a_mcast=False
  self.is_b_mcast=False
  self.tiled_mma=None
  self.occupancy=1
  self.num_dma_warp_groups=1
  self.num_mma_warp_groups=math.prod(self.atom_layout_mnk)
  self.num_warps_per_warp_group=4
  self.num_threads_per_warp_group=self.num_warps_per_warp_group*32
  self.threads_per_cta=(self.num_dma_warp_groups+self.num_mma_warp_groups)*self.num_threads_per_warp_group
  self.load_warp_id=0
  self.epi_store_warp_id=self.num_dma_warp_groups*self.num_warps_per_warp_group
  self.load_register_requirement=40
  self.mma_register_requirement=232
  self.smem_capacity=utils.get_smem_capacity_in_bytes('sm_90')
  self.ab_stage=None
  self.epi_stage=None
  self.a_smem_layout_staged=None
  self.b_smem_layout_staged=None
  self.epi_smem_layout_staged=None
  self.epi_tile=None
  self.shared_storage=None
  self.buffer_align_bytes=1024
  self.num_mma_threads=self.num_mma_warp_groups*self.num_threads_per_warp_group
  self.epilog_sync_barrier=pipeline.NamedBarrier(barrier_id=1,num_threads=self.num_mma_threads)
 def _setup_attributes(self):
  if self.tile_shape_mnk[0]not in[64,128]:
   raise ValueError('CTA tile shape M must be 64/128')
  if self.tile_shape_mnk[1]not in[64,128,256]:
   raise ValueError('CTA tile shape N must be 64/128/256')
  self.tiled_mma=sm90_utils.make_trivial_tiled_mma(self.a_dtype,self.b_dtype,self.a_layout.sm90_mma_major_mode(),self.b_layout.sm90_mma_major_mode(),self.acc_dtype,self.atom_layout_mnk,tiler_mn=(64,self.tile_shape_mnk[1]))
  F=cute.size(self.tiled_mma.shape_mnk,mode=[2])
  I=4
  self.tile_shape_mnk=(self.tile_shape_mnk[0],self.tile_shape_mnk[1],F*I)
  self.cta_layout_mnk=cute.make_layout((*self.cluster_shape_mn,1))
  self.num_mcast_ctas_a=self.cluster_shape_mn[1]
  self.num_mcast_ctas_b=self.cluster_shape_mn[0]
  self.is_a_mcast=self.num_mcast_ctas_a>1
  self.is_b_mcast=self.num_mcast_ctas_b>1
  N=self.atom_layout_mnk==(2,1,1)
  self.epi_tile=self._sm90_compute_tile_shape_or_override(self.tile_shape_mnk,self.c_dtype,is_cooperative=N)
  self.ab_stage,self.epi_stage=self._compute_stages(self.tile_shape_mnk,self.a_dtype,self.b_dtype,self.epi_tile,self.c_dtype,self.smem_capacity,self.occupancy)
  self.a_smem_layout_staged,self.b_smem_layout_staged,self.epi_smem_layout_staged=self._make_smem_layouts(self.tile_shape_mnk,self.epi_tile,self.a_dtype,self.a_layout,self.b_dtype,self.b_layout,self.ab_stage,self.c_dtype,self.c_layout,self.epi_stage)
 @cute.jit
 def __call__(self,a:cute.Tensor,b:cute.Tensor,c:cute.Tensor,packed_weight:cute.Tensor,max_active_clusters:cutlass.Constexpr,stream:cuda.CUstream):
  self.a_dtype=a.element_type
  self.b_dtype=b.element_type
  self.c_dtype=c.element_type
  self.a_layout=utils.LayoutEnum.from_tensor(a)
  self.b_layout=utils.LayoutEnum.from_tensor(b)
  self.c_layout=utils.LayoutEnum.from_tensor(c)
  if cutlass.const_expr(self.a_dtype.width==16 and self.a_dtype!=self.b_dtype):
   raise TypeError(f'Type mismatch: {self.a_dtype} != {self.b_dtype}')
  if cutlass.const_expr(self.a_dtype.width!=self.b_dtype.width):
   raise TypeError(f'Type width mismatch: {self.a_dtype.width} != {self.b_dtype.width}')
  if cutlass.const_expr(self.a_dtype.width!=16 and self.a_dtype.width!=8):
   raise TypeError('a_dtype should be float16, float8, or int8 ')
  self._setup_attributes()
  Q,I=self._make_tma_atoms_and_tensors(a,self.a_smem_layout_staged,(self.tile_shape_mnk[0],self.tile_shape_mnk[2]),self.cluster_shape_mn[1])
  V,N=self._make_tma_atoms_and_tensors(b,self.b_smem_layout_staged,(self.tile_shape_mnk[1],self.tile_shape_mnk[2]),self.cluster_shape_mn[0])
  Y,O=self._make_tma_store_atoms_and_tensors(c,self.epi_smem_layout_staged,self.epi_tile)
  F,Z=self._compute_grid(c,self.tile_shape_mnk,self.cluster_shape_mn,self.swizzle_size,self.raster_along_m,max_active_clusters)
  @cute.struct
  class SharedStorage:
   mainloop_pipeline_array_ptr:cute.struct.MemRange[cutlass.Int64,self.ab_stage*2]
   sA:cute.struct.Align[cute.struct.MemRange[self.a_dtype,cute.cosize(self.a_smem_layout_staged)],self.buffer_align_bytes]
   sB:cute.struct.Align[cute.struct.MemRange[self.b_dtype,cute.cosize(self.b_smem_layout_staged)],self.buffer_align_bytes]
   recv:cute.struct.Align[cute.struct.MemRange[cutlass.Float32,6144],128]
   rbar:cute.struct.MemRange[cutlass.Uint64,1]
  self.shared_storage=SharedStorage
  self.kernel(Q,I,V,N,Y,O,self.tiled_mma,self.cta_layout_mnk,self.a_smem_layout_staged,self.b_smem_layout_staged,self.epi_smem_layout_staged,F,packed_weight,c).launch(use_pdl=True,grid=(36,1,3),block=[self.threads_per_cta,1,1],cluster=(1,1,3),min_blocks_per_mp=1,stream=stream)
  return
 @cute.kernel
 def kernel(self,tma_atom_a:cute.CopyAtom,mA_mkl:cute.Tensor,tma_atom_b:cute.CopyAtom,mB_nkl:cute.Tensor,tma_atom_c:cute.CopyAtom,mC_mnl:cute.Tensor,tiled_mma:cute.TiledMma,cta_layout_mnk:cute.Layout,a_smem_layout_staged:cute.ComposedLayout,b_smem_layout_staged:cute.ComposedLayout,epi_smem_layout_staged:cute.ComposedLayout,tile_sched_params:utils.PersistentTileSchedulerParams,packed_weight:cute.Tensor,output:cute.Tensor):
  _H(True)
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  bi,_,_=cute.arch.thread_idx()
  aA=cute.arch.warp_idx()
  aA=cute.arch.make_warp_uniform(aA)
  if aA==0:
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_c)
  aC=0
  ks=cute.arch.block_idx()[2]
  Z=cta_layout_mnk.get_flat_coord(aC)
  aw=cute.make_layout_image_mask(cta_layout_mnk,Z,mode=1)
  aD=cute.make_layout_image_mask(cta_layout_mnk,Z,mode=0)
  aw=aw if self.is_a_mcast else 0
  aD=aD if self.is_b_mcast else 0
  aM=cute.slice_(a_smem_layout_staged,(None,None,0))
  aN=cute.slice_(b_smem_layout_staged,(None,None,0))
  aL=cute.size_in_bytes(self.a_dtype,aM)+cute.size_in_bytes(self.b_dtype,aN)
  bP=cutlass.utils.SmemAllocator()
  an=bP.allocate(self.shared_storage)
  Y=an.mainloop_pipeline_array_ptr.data_ptr()
  ak=pipeline.CooperativeGroup(pipeline.Agent.Thread)
  aU=self.num_mcast_ctas_a+self.num_mcast_ctas_b-1
  aB=aU*self.num_mma_warp_groups*self.num_warps_per_warp_group
  aj=pipeline.CooperativeGroup(pipeline.Agent.Thread,aB)
  Q=pipeline.PipelineTmaAsync.create(barrier_storage=Y,num_stages=self.ab_stage,producer_group=ak,consumer_group=aj,tx_count=aL,cta_layout_vmnk=cute.make_layout((1,*cta_layout_mnk.shape)),defer_sync=True)
  bC=an.recv.get_tensor(cute.make_layout(6144))
  aV=an.rbar.data_ptr()
  if bi==0:
   cute.arch.mbarrier_init(aV,1)
   cute.arch.mbarrier_arrive_and_expect_tx(aV,2*((10-ks)//3)*4096)
   cute.arch.mbarrier_init_fence()
  cute.arch.sync_threads()
  cute.arch.cluster_arrive_relaxed()
  pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn,is_relaxed=True)
  sA=an.sA.get_tensor(a_smem_layout_staged.outer,swizzle=a_smem_layout_staged.inner)
  sB=an.sB.get_tensor(b_smem_layout_staged.outer,swizzle=b_smem_layout_staged.inner)
  a6=an.sA.get_tensor(cute.make_layout((128,64),stride=(72,1)))
  aZ=cute.local_tile(mA_mkl,cute.slice_(self.tile_shape_mnk,(None,0,None)),(None,None,None))
  bu=cute.local_tile(mB_nkl,cute.slice_(self.tile_shape_mnk,(0,None,None)),(None,None,None))
  a4=cute.local_tile(mC_mnl,cute.slice_(self.tile_shape_mnk,(None,None,0)),(None,None,None))
  aP=cute.make_layout(cute.slice_(cta_layout_mnk,(0,None,0)).shape)
  aW=Z[1]
  bR,bQ=cute.nvgpu.cpasync.tma_partition(tma_atom_a,aW,aP,cute.group_modes(sA,0,2),cute.group_modes(aZ,0,2))
  aQ=cute.make_layout(cute.slice_(cta_layout_mnk,(None,0,0)).shape)
  aY=Z[0]
  bT,bS=cute.nvgpu.cpasync.tma_partition(tma_atom_b,aY,aQ,cute.group_modes(sB,0,2),cute.group_modes(bu,0,2))
  ay=cute.arch.make_warp_uniform(bi//self.num_threads_per_warp_group)
  am=cute.make_layout(self.num_mma_warp_groups,stride=self.num_threads_per_warp_group)
  aK=tiled_mma.get_slice(am(ay-self.num_dma_warp_groups))
  bV=aK.partition_A(sA)
  bW=aK.partition_B(sB)
  bh=tiled_mma.make_fragment_A(bV)
  bF=tiled_mma.make_fragment_B(bW)
  bU=aK.partition_C(a4)
  aX=bU.shape[:3]
  V=cute.make_rmem_tensor(aX,self.acc_dtype)
  aq=cute.size(aZ,mode=[3])
  aJ=ks*aq//3
  az=(ks+1)*aq//3-aJ
  pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
  au=ay<self.num_dma_warp_groups
  if au:
   cute.arch.setmaxregister_decrease(self.load_register_requirement)
  if aA==self.load_warp_id:
   ae=utils.StaticPersistentTileScheduler.create(tile_sched_params,(cutlass.Int32(0),cutlass.Int32(0),cute.arch.block_idx()[0]),(cutlass.Int32(36),cutlass.Int32(1),cutlass.Int32(1)))
   ah=ae.initial_work_tile_info()
   I=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer,self.ab_stage)
   while ah.is_valid_tile:
    O=ah.tile_idx
    ba=bQ[None,O[0],None,O[2]]
    bd=bS[None,O[1],None,O[2]]
    I.reset_count()
    for aH in range(az):
     Q.producer_acquire(I)
     bE=ba[None,I.count+aJ]
     a9=bR[None,I.index]
     b3=bd[None,I.count]
     bL=bT[None,I.index]
     cute.copy(tma_atom_a,bE,a9,tma_bar_ptr=Q.producer_get_barrier(I),mcast_mask=aw)
     with cute.arch.elect_one():
      aO=(O[1]*aq+aJ+aH)*4096
      bD=cute.make_tensor(packed_weight.iterator+aO,cute.make_layout(4096))
      bI=an.sB.get_tensor(b_smem_layout_staged.outer)
      a7=bI[None,None,I.index]
      br=cute.make_tensor(a7.iterator,cute.make_layout(4096))
      bM=cute.make_copy_atom(cute.nvgpu.cpasync.CopyBulkG2SOp(),self.b_dtype,num_bits_per_copy=65536)
      cute.copy(bM,bD,br,mbar_ptr=Q.producer_get_barrier(I))
     Q.producer_commit(I)
     I.advance()
    ae.advance_to_next_work()
    ah=ae.get_current_work()
  if not au:
   cute.arch.setmaxregister_increase(self.mma_register_requirement)
   ae=utils.StaticPersistentTileScheduler.create(tile_sched_params,(cutlass.Int32(0),cutlass.Int32(0),cute.arch.block_idx()[0]),(cutlass.Int32(36),cutlass.Int32(1),cutlass.Int32(1)))
   ah=ae.initial_work_tile_info()
   F=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer,self.ab_stage)
   N=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer,self.ab_stage)
   aE=cute.size(bh,mode=[2])
   aG=1
   al=min(aG,az)
   while ah.is_valid_tile:
    O=ah.tile_idx
    bz=a4[None,None,*O]
    F.reset_count()
    N.reset_count()
    V.fill(0.0)
    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE,True)
    cute.nvgpu.warpgroup.fence()
    for aH in range(al):
     _jv(Y+F.index,F.phase)
     for ax in cutlass.range_constexpr(aE):
      ag=(None,None,ax,F.index)
      cute.gemm(tiled_mma,V,bh[ag],bF[ag],V)
     cute.nvgpu.warpgroup.commit_group()
     F.advance()
    for aH in range(al,az):
     _jv(Y+F.index,F.phase)
     for ax in cutlass.range_constexpr(aE):
      ag=(None,None,ax,F.index)
      cute.gemm(tiled_mma,V,bh[ag],bF[ag],V)
     cute.nvgpu.warpgroup.commit_group()
     cute.nvgpu.warpgroup.wait_group(aG)
     Q.consumer_release(N)
     N.advance()
     F.advance()
    cute.nvgpu.warpgroup.wait_group(0)
    for aH in range(al):
     Q.consumer_release(N)
     N.advance()
    self.epilog_sync_barrier.arrive_and_wait()
    ap=bi-128
    bo=ap//32
    aT=ap%32
    aI=bo%3
    aR=cute.make_tensor(V.iterator,cute.make_layout(32))
    cute.arch.cluster_wait()
    if aI!=ks:
     bO=(ks-(ks>aI).to(cutlass.Int32))*3+bo//3
     for j4 in cutlass.range_constexpr(8):
      bA=bO*1024+aT*4+j4*128
      bG=tuple((_sR(aR[j4*4+q])for q in range(4)))
      cute.arch.store_async_dsmem(bC.iterator+cute.assume(bA,divby=4),bG,aV,aI)
    _i6(aV,0)
    if aI==ks:
     for bN in cutlass.range_constexpr(2):
      for j4 in cutlass.range_constexpr(8):
       bA=(bN*3+bo//3)*1024+aT*4+j4*128
       for q in cutlass.range_constexpr(4):
        aR[j4*4+q]+=bC[bA+q]
    if aI==ks:
     a8=tiled_mma.get_slice(ap)
     aS=a8.partition_C(a6)
     aF=cute.make_rmem_tensor_like(V,self.c_dtype)
     aF.store(V.load().to(self.c_dtype))
     cute.autovec_copy(aF,aS)
     cute.arch.sync_warp()
     aT=ap%32
     bX=ap//32
     for bH in cutlass.range_constexpr(4):
      e=aT+bH*32
      bK=bX*16+e//8
      bJ=e%8*8
      bD=cute.make_tensor(a6.iterator+bK*72+bJ,cute.make_layout(8))
      br=cute.make_tensor(output.iterator+(O[0]*128+bK)*output.stride[0]+(O[1]*64+bJ)*output.stride[1],cute.make_layout(8))
      _ju(bD.iterator,br.iterator)
     cute.arch.sync_warp()
    ae.advance_to_next_work()
    ah=ae.get_current_work()
 @staticmethod
 def _compute_stages(tile_shape_mnk:tuple[int,int,int],a_dtype:type[cutlass.Numeric],b_dtype:type[cutlass.Numeric],epi_tile:tuple[int,int],c_dtype:type[cutlass.Numeric],smem_capacity:int,occupancy:int)->tuple[int,int]:
  V=cute.slice_(tile_shape_mnk,(None,0,None))
  Y=cute.slice_(tile_shape_mnk,(0,None,None))
  F=cute.size(V)*a_dtype.width//8+cute.size(Y)*b_dtype.width//8
  N=cute.size(epi_tile)*c_dtype.width//8
  O=4
  Q=N*O
  I=1024
  Z=(smem_capacity//occupancy-(I+Q))//F
  return(7,O)
 @staticmethod
 def _sm90_compute_tile_shape_or_override(tile_shape_mnk:tuple[int,int,int],element_type:type[cutlass.Numeric],is_cooperative:bool=False,epi_tile_override:Optional[tuple[int,int]]=None)->tuple[int,int]:
  if epi_tile_override is not None:
   return epi_tile_override
  if is_cooperative:
   F=min(128,cute.size(tile_shape_mnk,mode=[0]))
   I=min(32,cute.size(tile_shape_mnk,mode=[1]))
   return(F,I)
  else:
   N=64 if element_type.width==8 else 32
   F=min(64,cute.size(tile_shape_mnk,mode=[0]))
   I=min(N,cute.size(tile_shape_mnk,mode=[1]))
   return(F,I)
 @staticmethod
 def _make_smem_layouts(tile_shape_mnk:tuple[int,int,int],epi_tile:tuple[int,int],a_dtype:type[cutlass.Numeric],a_layout:utils.LayoutEnum,b_dtype:type[cutlass.Numeric],b_layout:utils.LayoutEnum,ab_stage:int,c_dtype:type[cutlass.Numeric],c_layout:utils.LayoutEnum,epi_stage:int)->tuple[cute.ComposedLayout,cute.ComposedLayout,cute.ComposedLayout]:
  aj=cute.slice_(tile_shape_mnk,(None,0,None))
  O=a_layout.sm90_mma_major_mode()==cute.nvgpu.warpgroup.OperandMajorMode.K
  V=b_layout.sm90_mma_major_mode()==cute.nvgpu.warpgroup.OperandMajorMode.K
  ae=tile_shape_mnk[2 if O else 0]
  Q=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(a_layout,a_dtype,ae),a_dtype)
  I=cute.tile_to_shape(Q,cute.append(aj,ab_stage),order=(0,1,2)if O else(1,0,2))
  ak=cute.slice_(tile_shape_mnk,(0,None,None))
  ag=tile_shape_mnk[2 if V else 1]
  Y=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(b_layout,b_dtype,ag),b_dtype)
  N=cute.tile_to_shape(Y,cute.append(ak,ab_stage),order=(0,1,2)if V else(1,0,2))
  al=epi_tile
  ah=epi_tile[1]if c_layout.is_n_major_c()else epi_tile[0]
  Z=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(c_layout,c_dtype,ah),c_dtype)
  F=cute.tile_to_shape(Z,cute.append(al,epi_stage),order=(1,0,2)if c_layout.is_m_major_c()else(0,1,2))
  return(I,N,F)
 @staticmethod
 def _compute_grid(c:cute.Tensor,tile_shape_mnk:tuple[int,int,int],cluster_shape_mn:tuple[int,int],swizzle_size:int,raster_along_m:bool,max_active_clusters:cutlass.Constexpr)->tuple[int,int,int]:
  O=cute.slice_(tile_shape_mnk,(None,None,0))
  V=cute.zipped_divide(c,tiler=O)
  N=V[0,(None,None,None)].shape
  I=(*cluster_shape_mn,1)
  F=utils.PersistentTileSchedulerParams(N,I,swizzle_size,raster_along_m)
  Q=utils.StaticPersistentTileScheduler.get_grid_shape(F,max_active_clusters)
  return(F,Q)
 @staticmethod
 def _make_tma_store_atoms_and_tensors(tensor_c:cute.Tensor,epi_smem_layout_staged:cute.ComposedLayout,epi_tile:tuple[int,int])->tuple[cute.CopyAtom,cute.Tensor]:
  F=cute.slice_(epi_smem_layout_staged,(None,None,0))
  N,I=cute.nvgpu.cpasync.make_tiled_tma_atom(cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),tensor_c,F,epi_tile)
  return(N,I)
 @staticmethod
 def _make_tma_atoms_and_tensors(tensor:cute.Tensor,smem_layout_staged:cute.ComposedLayout,smem_tile:tuple[int,int],mcast_dim:int)->tuple[cute.CopyAtom,cute.Tensor]:
  O=cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()if mcast_dim==1 else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
  F=cute.slice_(smem_layout_staged,(None,None,0))
  N,I=cute.nvgpu.cpasync.make_tiled_tma_atom(O,tensor,F,smem_tile,num_multicast=mcast_dim)
  return(N,I)
 @staticmethod
 def is_valid_dtypes(a_dtype:Type[cutlass.Numeric],b_dtype:Type[cutlass.Numeric],acc_dtype:Type[cutlass.Numeric],c_dtype:Type[cutlass.Numeric],a_major:str,b_major:str)->bool:
  F=True
  I={cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2,cutlass.Uint8,cutlass.Int8}
  if a_dtype not in I:
   F=False
  if b_dtype not in I:
   F=False
  if a_dtype.width==16 and a_dtype!=b_dtype:
   F=False
  if a_dtype.width!=b_dtype.width:
   F=False
  if not a_dtype.is_same_kind(b_dtype):
   F=False
  if a_dtype.width==8 and a_major!='k'or(b_dtype.width==8 and b_major!='k'):
   F=False
  N={cutlass.Float32:{cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Float16:{cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Int32:{cutlass.Uint8,cutlass.Int8}}
  if a_dtype not in N[acc_dtype]:
   F=False
  O={cutlass.Float32:{cutlass.Float32,cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Float16:{cutlass.Float32,cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Int32:{cutlass.Float32,cutlass.Float16,cutlass.Int32,cutlass.Int8,cutlass.Uint8}}
  if c_dtype not in O[acc_dtype]:
   F=False
  return F
 @staticmethod
 def is_valid_tensor_alignment(m:int,n:int,k:int,l:int,ab_dtype:Type[cutlass.Numeric],c_dtype:Type[cutlass.Numeric],a_major:str,b_major:str,c_major:str)->bool:
  F=True
  def check_contigous_16B_alignment(dtype,is_mode0_major,tensor_shape):
   N=0 if is_mode0_major else 1
   I=tensor_shape[N]
   F=16*8//dtype.width
   return I%F==0
  if not check_contigous_16B_alignment(ab_dtype,a_major=='m',(m,k,l))or not check_contigous_16B_alignment(ab_dtype,b_major=='n',(n,k,l))or(not check_contigous_16B_alignment(c_dtype,c_major=='m',(m,n,l))):
   F=False
  return F
class _k5:
 @cute.jit
 def __call__(self,weight:cute.Tensor,packed:cute.Tensor,stream:cuda.CUstream):
  F=sm90_utils.make_smem_layout_b(utils.LayoutEnum.ROW_MAJOR,(128,64,64),cutlass.BFloat16,1)
  self.kernel(weight,packed,F).launch(grid=(36,128,1),block=(128,1,1),stream=stream)
 @cute.kernel
 def kernel(self,weight:cute.Tensor,packed:cute.Tensor,layout:cute.ComposedLayout):
  ae,_,_=cute.arch.thread_idx()
  I,N,_=cute.arch.block_idx()
  for V in cutlass.range(32,unroll=1):
   O=V*128+ae
   Z,Y=(O//64,O%64)
   F=layout.outer((Z,Y,0))*2
   Q=(F^F>>3&112)//2
   packed[(I*128+N)*4096+Q]=weight[I*64+Z,N*64+Y]
def _vh(weight,m=None,n=None,k=None):
 m=128 if m is None else int(m)
 n=2304 if n is None else int(n)
 k=8192 if k is None else int(k)
 if(m,n,k)!=(128,2304,8192):
  return None
 prepared=weight.contiguous()
 N=torch.empty((n*k,),device=weight.device,dtype=torch.bfloat16)
 F=cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
 cw=from_dlpack(prepared.unsqueeze(0).permute(1,2,0),assumed_align=16)
 cp=from_dlpack(N,assumed_align=16)
 Q=cute.compile(_k5(),from_dlpack(prepared,assumed_align=16),cp,F)
 Q(from_dlpack(prepared,assumed_align=16),cp,F)
 Z=torch.zeros((1,m,k),device=weight.device,dtype=torch.bfloat16).permute(1,2,0)
 sy=torch.empty((1,m,n),device=weight.device,dtype=torch.bfloat16).permute(1,2,0)
 V,Y=(from_dlpack(Z,assumed_align=16),from_dlpack(sy,assumed_align=16))
 O=_lS(cutlass.Float32,(128,64),(1,1),1,True)
 I=cutlass.utils.HardwareInfo().get_max_active_clusters(1)
 compiled=cute.compile(O,V,cw,Y,cp,I,F)
 compiled(V,cw,Y,cp,F)
 def runner(x):
  if tuple(x.shape)!=(m,k)or x.dtype!=torch.bfloat16 or x.device!=prepared.device:
   raise ValueError('input does not match prepared projection')
  x=x.contiguous()
  y=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
  compiled(from_dlpack(x.unsqueeze(0).permute(1,2,0),assumed_align=16),cw,from_dlpack(y.unsqueeze(0).permute(1,2,0),assumed_align=16),cp,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 return runner
from cutlass.cute.runtime import from_dlpack,make_fake_stream
from cutlass._mlir import ir as o_m008_ir
@qkv_gate_m128_dsl_user_op
def _sM(ptr,stream=False,*,loc=None,ip=None):
 I='ld.global.nc.L1::no_allocate.v4.u32'if stream else'ld.global.nc.v4.u32'
 F=qkv_gate_m128_llvm.inline_asm(o_m008_ir.Type.parse('!llvm.struct<(i32, i32, i32, i32)>'),[ptr.toint(loc=loc,ip=ip).ir_value(loc=loc,ip=ip)],I+' {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return tuple((cutlass.Uint32(qkv_gate_m128_llvm.extractvalue(cutlass.Uint32.mlir_type,F,[i],loc=loc,ip=ip))for i in range(4)))
@qkv_gate_m128_dsl_user_op
def _p2(a0,a1,a2,a3,b0,b1,c0,c1,c2,c3,*,loc=None,ip=None):
 I=[v.ir_value(loc=loc,ip=ip)for v in(a0,a1,a2,a3,b0,b1,c0,c1,c2,c3)]
 F=qkv_gate_m128_llvm.inline_asm(o_m008_ir.Type.parse('!llvm.struct<(f32, f32, f32, f32)>'),I,'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};','=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f',has_side_effects=True,loc=loc,ip=ip)
 return tuple((cutlass.Float32(qkv_gate_m128_llvm.extractvalue(cutlass.Float32.mlir_type,F,[i],loc=loc,ip=ip))for i in range(4)))
class _p0:
 def __init__(self,m,n,k):
  self.m,self.n,self.k=(m,n,k)
  self.steps=k//32
  self.sw=self.steps//16
 @cute.jit
 def __call__(self,w:cute.Tensor,x:cute.Tensor,y:cute.Tensor,stream:cuda.CUstream):
  self.kernel(w,x,y).launch(use_pdl=True,grid=(self.n//16,cute.ceil_div(self.m,8),1),block=(512,1,1),min_blocks_per_mp=4,preferred_smem_carveout=25,stream=stream)
 @cute.kernel
 def kernel(self,w:cute.Tensor,x:cute.Tensor,y:cute.Tensor):
  _H()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  al,_,_=cute.arch.thread_idx()
  ag,tb,_=cute.arch.block_idx()
  if cutlass.const_expr(self.m<=8):
   tb=0
  F,Q=(al%32,al//32)
  Y=cute.make_rmem_tensor(cute.make_layout((2,4),stride=(4,1)),cutlass.Uint32)
  xx=cute.make_rmem_tensor(cute.make_layout(4),cutlass.Uint32)
  I=cute.make_rmem_tensor(cute.make_layout(4),cutlass.Float32)
  I.fill(0.0)
  for s in cutlass.range(self.sw,unroll=1):
   ae=Q*self.sw+s
   N=tb*8+F//4
   if cutlass.const_expr(self.m%8==0)or N<self.m:
    xv=_sM(x.iterator+N*self.k+ae*32+F%4*8)
    for q in cutlass.range_constexpr(4):
     xx[q]=xv[q]
   else:
    for q in cutlass.range_constexpr(4):
     xx[q]=cutlass.Uint32(0)
   for Z in cutlass.range_constexpr(2):
    av=_sM(w.iterator+(ag*self.steps+ae)*512+F*8+Z*256,True)
    for q in cutlass.range_constexpr(4):
     Y[Z,q]=av[q]
   for kh in cutlass.range_constexpr(2):
    q=kh*2
    c=_p2(Y[0,q],Y[1,q],Y[0,q+1],Y[1,q+1],xx[q],xx[q+1],I[0],I[1],I[2],I[3])
    for i in cutlass.range_constexpr(4):
     I[i]=c[i]
  V=utils.SmemAllocator()
  ak=V.allocate_tensor(cutlass.Float32,cute.make_layout(15*128))
  if Q>0:
   for q in cutlass.range_constexpr(4):
    ak[(Q-1)*128+q*32+F]=I[q]
  cute.arch.barrier()
  if Q==0:
   for ah in cutlass.range_constexpr(1,16):
    for q in cutlass.range_constexpr(4):
     I[q]+=ak[(ah-1)*128+q*32+F]
   for q in cutlass.range_constexpr(4):
    N=tb*8+2*(F%4)+q%2
    an=ag*16+F//4+q//2*8
    if cutlass.const_expr(self.m%8==0)or N<self.m:
     y[N,an]=I[q].to(cutlass.BFloat16)
def _w6(weight,m=None,n=None,k=None):
 m=8 if m is None else int(m)
 n=8192 if n is None else int(n)
 k=1024 if k is None else int(k)
 if m<1 or n<16 or n>weight.shape[0]or n%16 or(k<512)or(k>weight.shape[1])or k%512:
  raise ValueError('invalid short-K O dimensions')
 if weight.dtype!=torch.bfloat16 or not weight.is_cuda:
  raise ValueError('O weights must be CUDA BF16')
 packed=weight[:n,:k].contiguous().view(n//16,2,8,k//32,4,8).permute(0,3,1,2,4,5).contiguous().view(-1)
 cw=from_dlpack(packed,assumed_align=16)
 I=torch.empty((m,k),dtype=torch.bfloat16,device=weight.device)
 N=torch.empty((m,n),dtype=torch.bfloat16,device=weight.device)
 F=cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
 compiled=cute.compile(_p0(m,n,k),cw,from_dlpack(I,assumed_align=16),from_dlpack(N,assumed_align=16),F)
 def runner(x):
  if x.shape!=(m,k)or x.dtype!=torch.bfloat16 or x.device!=packed.device:
   raise ValueError('O input shape/dtype/device mismatch')
  I=x.contiguous()
  F=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
  compiled(cw,from_dlpack(I,assumed_align=16),from_dlpack(F,assumed_align=16),cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return F
 return runner
_c0,_dR,_h7,_gx=cutlass.Uint32,cutlass.Int32,cutlass.Float32,cutlass.Int64
_dI,_tv=4,4
def _gy(res,asm,cons,*vals,side=False,loc=None,ip=None):
 F=[v.ir_value(loc=loc,ip=ip)for v in vals]
 if not res:
  qkv_gate_m128_llvm.inline_asm(None,F,asm,cons,has_side_effects=True,loc=loc,ip=ip)
  return None
 if len(res)==1:
  return res[0](qkv_gate_m128_llvm.inline_asm(res[0].mlir_type,F,asm,cons,has_side_effects=side,loc=loc,ip=ip))
 N=o_m008_ir.Type.parse('!llvm.struct<('+','.join(str(t.mlir_type)for t in res)+')>')
 r=qkv_gate_m128_llvm.inline_asm(N,F,asm,cons,has_side_effects=side,loc=loc,ip=ip)
 return tuple(t(qkv_gate_m128_llvm.extractvalue(t.mlir_type,r,[i],loc=loc,ip=ip))for i,t in enumerate(res))
@qkv_gate_m128_dsl_user_op
def _rn(addr,n,hint='',*,loc=None,ip=None):
 F=','.join('$'+str(i)for i in range(n))
 r=_gy((_c0,)*n,f'ld.global.nc{hint}.v{n}.u32 {{{F}}}, [${n}];',','.join(['=r']*n+['l']),_gx(addr),loc=loc,ip=ip)
 return r
@qkv_gate_m128_dsl_user_op
def _Ds(addr,pred,*,loc=None,ip=None):
 return _gy((_c0,)*4,'{ .reg .pred p; setp.ne.b32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; ''mov.b32 $2, 0; mov.b32 $3, 0; @p ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4]; }','=r,=r,=r,=r,l,r',_gx(addr),_dR(pred),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _tw(p,*,loc=None,ip=None):
 return _gy((_c0,),'{ .reg .pred q; .reg .b32 m; setp.ne.b32 q, $1, 0; ''vote.sync.ballot.b32 m, q, 0xffffffff; popc.b32 $0, m; }','=r,r',_dR(p),side=True,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _k0(a,b,sel,*,loc=None,ip=None):
 return _gy((_c0,),f'prmt.b32 $0, $1, $2, {sel};','=r,r,r',a,b,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _BX(v,*,loc=None,ip=None):
 return _gy((_c0,),'shf.l.wrap.b32 $0, $1, $1, 4;','=r,r',v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _oq(c,a,b0,b1,*,loc=None,ip=None):
 return _gy((_h7,)*4,'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, ''{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',*a,b0,b1,*c,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _uD(addr,v0,v1,*,loc=None,ip=None):
 _gy((),'{ .reg .b32 r; cvt.rn.bf16x2.f32 r, $2, $1; st.global.b32 [$0], r; }','l,f,f,~{memory}',_gx(addr),v0,v1,loc=loc,ip=ip)
def _AU(r,base4):
 d=[]
 for h in range(2):
  Q,F,I=r[4+h],r[2*h],r[2*h+1]
  N=(Q&0x87878787)+base4
  O=(_BX(Q)&0x87878787)+base4
  d+=[_k0(F,N,0x5140),_k0(F,N,0x7362),_k0(I,O,0x5140),_k0(I,O,0x7362)]
 return d
class _uC:
 def __init__(self,m,n,k):
  self.m,self.n,self.k=m,n,k
  self.T,self.S=n//16,k//32
  self.J=self.S//_dI
  self.NG=(m+7)//8
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,base4:cutlass.Uint32,stream:cuda.CUstream):
  self.kernel(wb,x,y,base4).launch(use_pdl=True,grid=(self.T,1,1),block=(self.J*32,1,1),max_number_threads=(self.J*32,1,1),min_blocks_per_mp=_tv,preferred_smem_carveout=25,stream=stream)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,base4:cutlass.Uint32):
  _H()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  aD,_,_=cute.arch.thread_idx()
  t,_,_=cute.arch.block_idx()
  I,jw=aD%32,aD//32
  g,tq=I//4,I%4
  kw,Q=_dI,self.NG
  Z=wb.iterator.toint()+_gx(t*(256+self.S*768))
  e0,e1=_rn(Z+I*8,2)
  aB=[]
  for c in cutlass.range_constexpr(kw):
   ub=Z+256+(jw*kw+c)*768
   aB.append(_rn(ub+I*16,4,'.L1::no_allocate')+_rn(ub+512+I*8,2,'.L1::no_allocate'))
  xr={}
  for c in cutlass.range_constexpr(kw):
   for j in cutlass.range_constexpr(Q):
    ae=8*j+g
    xp=x.iterator.toint()+_gx((ae*self.k+(jw*kw+c)*32+tq*8)*2)
    xr[c,j]=_Ds(xp,(ae<self.m).to(_dR))
  F=cute.make_rmem_tensor(cute.make_layout(Q*4),_h7)
  F.fill(0.0)
  for c in cutlass.range_constexpr(kw):
   d=_AU(aB[c],base4)
   for s in cutlass.range_constexpr(2):
    for j in cutlass.range_constexpr(Q):
     v4=_oq([F[j*4+i]for i in range(4)],[d[2*s],d[4+2*s],d[2*s+1],d[5+2*s]],xr[c,j][2*s],xr[c,j][2*s+1])
     for i in cutlass.range_constexpr(4):
      F[j*4+i]=v4[i]
  ew=((e0>>16)&0x1F).to(_dR)
  aA=(e0>>31)!=0
  am=_dR(_tw((aA&(ew<jw)).to(_dR)))
  aL=_dR(_tw((aA&(ew==jw)).to(_dR)))
  ah=cute.make_rmem_tensor(cute.make_layout(Q*4),_h7)
  ah.fill(0.0)
  aj=cute.make_rmem_tensor(cute.make_layout(Q*4),_h7)
  aj.fill(0.0)
  for e in cutlass.range(am,am+aL,unroll=1):
   p=_c0(cute.arch.shuffle_sync(e0,e))
   tv=_c0(cute.arch.shuffle_sync(e1,e))
   i=p&15
   uc=(p>>4)&7
   sh=(i&1)*16
   N=((p>>7)&31)==I
   wt=cutlass.select_(N,(tv&0xFFFF)<<sh,_c0(0))
   wd=cutlass.select_(N,(tv>>16)<<sh,_c0(0))
   ar=((i>>3)&1)+((i>>1)&1)*2
   hs=((i>>2)&1)!=0
   at,ad=[],[]
   for q in cutlass.range_constexpr(4):
    at.append(cutlass.select_(ar==q,wt,_c0(0)))
    ad.append(cutlass.select_(ar==q,wd,_c0(0)))
   for j in cutlass.range_constexpr(self.NG):
    V=[[],[]]
    for h in cutlass.range_constexpr(2):
     for c in cutlass.range_constexpr(_dI):
      V[h].append(cutlass.select_(hs,xr[c,j][2+h],xr[c,j][h]))
    for lb in cutlass.range_constexpr(_dI.bit_length()-1):
     aK=(uc&(1<<lb))!=0
     nx=[[],[]]
     for h in cutlass.range_constexpr(2):
      for q in cutlass.range_constexpr(_dI>>(lb+1)):
       nx[h].append(cutlass.select_(aK,V[h][2*q+1],V[h][2*q]))
     V=nx
    v4=_oq([aj[j*4+q]for q in range(4)],at,V[0][0],V[1][0])
    w4=_oq([ah[j*4+q]for q in range(4)],ad,V[0][0],V[1][0])
    for q in cutlass.range_constexpr(4):
     aj[j*4+q]=v4[q]
     ah[j*4+q]=w4[q]
  for q in cutlass.range_constexpr(Q*4):
   F[q]=(F[q]+ah[q])+aj[q]
  na=Q*4
  aC=utils.SmemAllocator().allocate_tensor(_h7,cute.make_layout((self.J-1)*na*32))
  if jw>0:
   for q in cutlass.range_constexpr(na):
    aC[((jw-1)*na+q)*32+I]=F[q]
  cute.arch.sync_threads()
  if jw==0:
   for jj in cutlass.range_constexpr(self.J-1):
    for q in cutlass.range_constexpr(na):
     F[q]=F[q]+aC[(jj*na+q)*32+I]
   ak=(g%2).to(_dR)
   for j in cutlass.range_constexpr(Q):
    for h in cutlass.range_constexpr(2):
     ob=j*4+2*h
     N,al=F[ob],F[ob+1]
     if ak==1:
      N,al=F[ob+1],F[ob]
     az=cute.arch.shuffle_sync_bfly(al,4)
     ae=8*j+2*tq+ak
     aR=16*t+8*h+g-ak
     lo,hi=N,az
     if ak==1:
      lo,hi=az,N
     if ae<self.m:
      _uD(y.iterator.toint()+_gx((ae*self.n+aR)*2),lo,hi)
def _CH(w):
 n,k=w.shape
 T,S=n//16,k//32
 an=w.view(T,2,8,S,4,8).permute(0,3,2,4,1,5).reshape(T,S,32,16)
 Q=an.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 hi,au=Q>>8,Q&0xFF
 Y,V=hi&0x7F,hi>>7
 aw=torch.bincount(Y.flatten(),minlength=128)
 F=int(torch.stack([aw[i:i+8].sum()for i in range(121)]).argmax())
 o=(Y-F).clamp(0,7)
 aA=(Y<F)|(Y>F+7)
 al=torch.cat([(o[...,G:G+4]|(V[...,G+4:G+8]<<3)|(o[...,[G+5,G+6,G+7,G+4]]<<4)|(V[...,G:G+4]<<7))for G in(0,8)],dim=-1).to(torch.uint8)
 ap=torch.cat([au.to(torch.uint8).reshape(T,S,512),al.reshape(T,S,256)],dim=-1)
 N,ji,li,ii=aA.nonzero(as_tuple=True)
 Z=torch.bincount(N,minlength=T)
 if N.numel()and int(Z.max())>32:
  return None
 am=((((V<<7)|(F+o))<<8)|au)[N,ji,li,ii]
 ag=(1<<31)|((ji//_dI)<<16)|(li<<7)|((ji%_dI)<<4)|ii
 aj=Q[N,ji,li,ii].to(torch.int64)|((am^0x8000).to(torch.int64)<<16)
 O=torch.argsort(N*64+ji//_dI)
 N,ag,aj=N[O],ag[O],aj[O]
 ah=torch.arange(N.numel(),device=w.device)-(torch.cumsum(Z,0)-Z)[N]
 I=torch.zeros(T,32,2,dtype=torch.int64,device=w.device)
 I[N,ah,0]=ag.to(torch.int64)
 I[N,ah,1]=aj
 I=torch.where(I>=2**31,I-2**32,I).to(torch.int32)
 aC=torch.cat([I.view(torch.uint8).view(T,256),ap.reshape(T,S*768)],dim=1).contiguous()
 return aC.view(-1),F*0x01010101
def _p1(m,n,k):
 def fake(dtype,shape):
  F=tuple(int(torch.tensor(shape[i+1:]).prod())for i in range(len(shape)))
  return cute.runtime.make_fake_tensor(dtype,tuple(shape),stride=F,assumed_align=16)
 return(fake(cutlass.Uint8,(n//16*(256+k//32*768),)),fake(cutlass.BFloat16,(m,k)),fake(cutlass.BFloat16,(m,n)),cutlass.Uint32(0),cuda.CUstream(0))
def _BW(m,n,k):
 t=cute.runtime.make_fake_tensor
 return[(_uC(m,n,k),_p1(m,n,k)),(_p0(m,n,k),(t(cutlass.BFloat16,(n*k,),stride=(1,),assumed_align=16),t(cutlass.BFloat16,(m,k),stride=(k,1),assumed_align=16),t(cutlass.BFloat16,(m,n),stride=(n,1),assumed_align=16),cuda.CUstream(0)))]
def _BO(weight,m=None,n=None,k=None):
 m=8 if m is None else int(m)
 n=8192 if n is None else int(n)
 k=1024 if k is None else int(k)
 if m<1 or m>8 or n<16 or n>weight.shape[0]or n%16 or k<32*_dI or k>weight.shape[1]or k%(32*_dI)or(k//(32*_dI))>32:
  raise ValueError('invalid o m <= 8 dimensions')
 if weight.dtype!=torch.bfloat16 or not weight.is_cuda:
  raise ValueError('O weights must be CUDA BF16')
 p=_CH(weight[:n,:k].contiguous())
 if p is None:
  return _w6(weight,m,n,k)
 wb,F=p
 fn=cute.compile(_uC(m,n,k),*_p1(m,n,k))
 cwb,b4=from_dlpack(wb,assumed_align=16),cutlass.Uint32(F)
 def runner(x):
  if x.shape!=(m,k)or x.dtype!=torch.bfloat16 or x.device!=wb.device:
   raise ValueError('O input shape/dtype/device mismatch')
  F=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
  fn(cwb,from_dlpack(x.contiguous(),assumed_align=16),from_dlpack(F,assumed_align=16),b4,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return F
 runner.keep=wb
 return runner
from typing import Optional,Tuple,Type
class _lq:
 def __init__(self,acc_dtype:type[cutlass.Numeric],tile_shape_mn:tuple[int,int],cluster_shape_mn:tuple[int,int],swizzle_size:int,raster_along_m:bool):
  self.acc_dtype=acc_dtype
  self.cluster_shape_mn=cluster_shape_mn
  self.swizzle_size=swizzle_size
  self.raster_along_m=raster_along_m
  self.mma_inst_shape_mn=None
  self.tile_shape_mnk=(*tile_shape_mn,1)
  self.atom_layout_mnk=(2,1,1)if self.tile_shape_mnk[0]>64 and self.tile_shape_mnk[1]>128 else(1,1,1)
  self.num_mcast_ctas_a=None
  self.num_mcast_ctas_b=None
  self.is_a_mcast=False
  self.is_b_mcast=False
  self.tiled_mma=None
  self.occupancy=1
  self.num_dma_warp_groups=1
  self.num_mma_warp_groups=math.prod(self.atom_layout_mnk)
  self.num_warps_per_warp_group=4
  self.num_threads_per_warp_group=self.num_warps_per_warp_group*32
  self.threads_per_cta=(self.num_dma_warp_groups+self.num_mma_warp_groups)*self.num_threads_per_warp_group
  self.load_warp_id=0
  self.epi_store_warp_id=self.num_dma_warp_groups*self.num_warps_per_warp_group
  self.load_register_requirement=40
  self.mma_register_requirement=232
  self.smem_capacity=utils.get_smem_capacity_in_bytes('sm_90')
  self.ab_stage=None
  self.epi_stage=None
  self.a_smem_layout_staged=None
  self.b_smem_layout_staged=None
  self.epi_smem_layout_staged=None
  self.epi_tile=None
  self.shared_storage=None
  self.buffer_align_bytes=1024
  self.num_mma_threads=self.num_mma_warp_groups*self.num_threads_per_warp_group
  self.epilog_sync_barrier=pipeline.NamedBarrier(barrier_id=1,num_threads=self.num_mma_threads)
 def _setup_attributes(self):
  if self.tile_shape_mnk[0]not in[64,128]:
   raise ValueError('CTA tile shape M must be 64/128')
  if self.tile_shape_mnk[1]not in[64,128,256]:
   raise ValueError('CTA tile shape N must be 64/128/256')
  self.tiled_mma=sm90_utils.make_trivial_tiled_mma(self.a_dtype,self.b_dtype,self.a_layout.sm90_mma_major_mode(),self.b_layout.sm90_mma_major_mode(),self.acc_dtype,self.atom_layout_mnk,tiler_mn=(64,self.tile_shape_mnk[1]))
  F=cute.size(self.tiled_mma.shape_mnk,mode=[2])
  I=8
  self.tile_shape_mnk=(self.tile_shape_mnk[0],self.tile_shape_mnk[1],F*I)
  self.cta_layout_mnk=cute.make_layout((*self.cluster_shape_mn,1))
  self.num_mcast_ctas_a=self.cluster_shape_mn[1]
  self.num_mcast_ctas_b=self.cluster_shape_mn[0]
  self.is_a_mcast=self.num_mcast_ctas_a>1
  self.is_b_mcast=self.num_mcast_ctas_b>1
  N=self.atom_layout_mnk==(2,1,1)
  self.epi_tile=self._sm90_compute_tile_shape_or_override(self.tile_shape_mnk,self.c_dtype,is_cooperative=N)
  self.ab_stage,self.epi_stage=self._compute_stages(self.tile_shape_mnk,self.a_dtype,self.b_dtype,self.epi_tile,self.c_dtype,self.smem_capacity,self.occupancy)
  self.a_smem_layout_staged,self.b_smem_layout_staged,self.epi_smem_layout_staged=self._make_smem_layouts(self.tile_shape_mnk,self.epi_tile,self.a_dtype,self.a_layout,self.b_dtype,self.b_layout,self.ab_stage,self.c_dtype,self.c_layout,self.epi_stage)
 @cute.jit
 def __call__(self,a:cute.Tensor,b:cute.Tensor,c:cute.Tensor,max_active_clusters:cutlass.Constexpr,stream:cuda.CUstream):
  self.a_dtype=a.element_type
  self.b_dtype=b.element_type
  self.c_dtype=c.element_type
  self.a_layout=utils.LayoutEnum.from_tensor(a)
  self.b_layout=utils.LayoutEnum.from_tensor(b)
  self.c_layout=utils.LayoutEnum.from_tensor(c)
  if cutlass.const_expr(self.a_dtype.width==16 and self.a_dtype!=self.b_dtype):
   raise TypeError(f'Type mismatch: {self.a_dtype} != {self.b_dtype}')
  if cutlass.const_expr(self.a_dtype.width!=self.b_dtype.width):
   raise TypeError(f'Type width mismatch: {self.a_dtype.width} != {self.b_dtype.width}')
  if cutlass.const_expr(self.a_dtype.width!=16 and self.a_dtype.width!=8):
   raise TypeError('a_dtype should be float16, float8, or int8 ')
  self._setup_attributes()
  Q,I=self._make_tma_atoms_and_tensors(a,self.a_smem_layout_staged,(self.tile_shape_mnk[0],self.tile_shape_mnk[2]),self.cluster_shape_mn[1])
  V,N=self._make_tma_atoms_and_tensors(b,self.b_smem_layout_staged,(self.tile_shape_mnk[1],self.tile_shape_mnk[2]),self.cluster_shape_mn[0])
  Y,O=self._make_tma_store_atoms_and_tensors(c,self.epi_smem_layout_staged,self.epi_tile)
  F,Z=self._compute_grid(c,self.tile_shape_mnk,self.cluster_shape_mn,self.swizzle_size,self.raster_along_m,max_active_clusters)
  @cute.struct
  class SharedStorage:
   mainloop_pipeline_array_ptr:cute.struct.MemRange[cutlass.Int64,self.ab_stage*2]
   sA:cute.struct.Align[cute.struct.MemRange[self.a_dtype,cute.cosize(self.a_smem_layout_staged)],self.buffer_align_bytes]
   sB:cute.struct.Align[cute.struct.MemRange[self.b_dtype,cute.cosize(self.b_smem_layout_staged)],self.buffer_align_bytes]
   sC:cute.struct.Align[cute.struct.MemRange[self.c_dtype,cute.cosize(self.epi_smem_layout_staged)],self.buffer_align_bytes]
  self.shared_storage=SharedStorage
  self.kernel(Q,I,V,N,Y,O,self.tiled_mma,self.cta_layout_mnk,self.a_smem_layout_staged,self.b_smem_layout_staged,self.epi_smem_layout_staged,F).launch(use_pdl=True,grid=Z,block=[self.threads_per_cta,1,1],cluster=(*self.cluster_shape_mn,1),min_blocks_per_mp=1,stream=stream)
  return
 @cute.kernel
 def kernel(self,tma_atom_a:cute.CopyAtom,mA_mkl:cute.Tensor,tma_atom_b:cute.CopyAtom,mB_nkl:cute.Tensor,tma_atom_c:cute.CopyAtom,mC_mnl:cute.Tensor,tiled_mma:cute.TiledMma,cta_layout_mnk:cute.Layout,a_smem_layout_staged:cute.ComposedLayout,b_smem_layout_staged:cute.ComposedLayout,epi_smem_layout_staged:cute.ComposedLayout,tile_sched_params:utils.PersistentTileSchedulerParams):
  _H(True)
  cute.arch.griddepcontrol_wait()
  bN,_,_=cute.arch.thread_idx()
  az=cute.arch.warp_idx()
  az=cute.arch.make_warp_uniform(az)
  if az==0:
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_c)
  aG=cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
  Z=cta_layout_mnk.get_flat_coord(aG)
  aw=cute.make_layout_image_mask(cta_layout_mnk,Z,mode=1)
  ax=cute.make_layout_image_mask(cta_layout_mnk,Z,mode=0)
  aw=aw if self.is_a_mcast else 0
  ax=ax if self.is_b_mcast else 0
  aV=cute.slice_(a_smem_layout_staged,(None,None,0))
  aW=cute.slice_(b_smem_layout_staged,(None,None,0))
  aU=cute.size_in_bytes(self.a_dtype,aV)+cute.size_in_bytes(self.b_dtype,aW)
  bP=cutlass.utils.SmemAllocator()
  aL=bP.allocate(self.shared_storage)
  aq=aL.mainloop_pipeline_array_ptr.data_ptr()
  al=pipeline.CooperativeGroup(pipeline.Agent.Thread)
  a9=self.num_mcast_ctas_a+self.num_mcast_ctas_b-1
  aF=a9*self.num_mma_warp_groups*self.num_warps_per_warp_group
  ak=pipeline.CooperativeGroup(pipeline.Agent.Thread,aF)
  O=pipeline.PipelineTmaAsync.create(barrier_storage=aq,num_stages=self.ab_stage,producer_group=al,consumer_group=ak,tx_count=aU,cta_layout_vmnk=cute.make_layout((1,*cta_layout_mnk.shape)),defer_sync=True)
  pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn,is_relaxed=True)
  sA=aL.sA.get_tensor(a_smem_layout_staged.outer,swizzle=a_smem_layout_staged.inner)
  sB=aL.sB.get_tensor(b_smem_layout_staged.outer,swizzle=b_smem_layout_staged.inner)
  sC=aL.sC.get_tensor(epi_smem_layout_staged.outer,swizzle=epi_smem_layout_staged.inner)
  bi=cute.local_tile(mA_mkl,cute.slice_(self.tile_shape_mnk,(None,0,None)),(None,None,None))
  bJ=cute.local_tile(mB_nkl,cute.slice_(self.tile_shape_mnk,(0,None,None)),(None,None,None))
  bo=cute.local_tile(mC_mnl,cute.slice_(self.tile_shape_mnk,(None,None,0)),(None,None,None))
  aY=cute.make_layout(cute.slice_(cta_layout_mnk,(0,None,0)).shape)
  ba=Z[1]
  bR,bQ=cute.nvgpu.cpasync.tma_partition(tma_atom_a,ba,aY,cute.group_modes(sA,0,2),cute.group_modes(bi,0,2))
  aZ=cute.make_layout(cute.slice_(cta_layout_mnk,(None,0,0)).shape)
  bh=Z[0]
  bT,bS=cute.nvgpu.cpasync.tma_partition(tma_atom_b,bh,aZ,cute.group_modes(sB,0,2),cute.group_modes(bJ,0,2))
  aC=cute.arch.make_warp_uniform(bN//self.num_threads_per_warp_group)
  an=cute.make_layout(self.num_mma_warp_groups,stride=self.num_threads_per_warp_group)
  aT=tiled_mma.get_slice(an(aC-self.num_dma_warp_groups))
  bV=aT.partition_A(sA)
  bW=aT.partition_B(sB)
  bD=tiled_mma.make_fragment_A(bV)
  bM=tiled_mma.make_fragment_B(bW)
  bU=aT.partition_C(bo)
  bd=bU.shape[:3]
  ae=cute.make_rmem_tensor(bd,self.acc_dtype)
  aD=cute.size(bi,mode=[3])
  pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
  au=aC<self.num_dma_warp_groups
  if au:
   cute.arch.setmaxregister_decrease(self.load_register_requirement)
  if az==self.load_warp_id:
   V=utils.StaticPersistentTileScheduler.create(tile_sched_params,cute.arch.block_idx(),cute.arch.grid_dim())
   aj=V.initial_work_tile_info()
   F=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer,self.ab_stage)
   while aj.is_valid_tile:
    Q=aj.tile_idx
    bB=bQ[None,Q[0],None,Q[2]]
    bC=bS[None,Q[1],None,Q[2]]
    F.reset_count()
    for a5 in range(aD):
     O.producer_acquire(F)
     bK=bB[None,F.count]
     br=bR[None,F.index]
     bL=bC[None,F.count]
     bu=bT[None,F.index]
     cute.copy(tma_atom_a,bK,br,tma_bar_ptr=O.producer_get_barrier(F),mcast_mask=aw)
     cute.copy(tma_atom_b,bL,bu,tma_bar_ptr=O.producer_get_barrier(F),mcast_mask=ax)
     O.producer_commit(F)
     F.advance()
    V.advance_to_next_work()
    aj=V.get_current_work()
   O.producer_tail(F)
  if not au:
   cute.arch.setmaxregister_increase(self.mma_register_requirement)
   V=utils.StaticPersistentTileScheduler.create(tile_sched_params,cute.arch.block_idx(),cute.arch.grid_dim())
   aj=V.initial_work_tile_info()
   I=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer,self.ab_stage)
   N=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer,self.ab_stage)
   aI=cute.size(bD,mode=[2])
   aX=sm90_utils.sm90_get_smem_store_op(self.c_layout,elem_ty_d=self.c_dtype,elem_ty_acc=self.acc_dtype)
   a7=cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(),4),self.c_dtype)
   aM=cute.make_tiled_copy_C_atom(a7,tiled_mma)
   ap=cute.make_tiled_copy_S(aX,aM)
   aK=ap.get_slice(bN-self.num_dma_warp_groups*self.num_threads_per_warp_group)
   bz=aK.partition_D(sC)
   bE=ap.retile(ae)
   bA=cute.shape(aK.partition_S(sC))
   aE=cute.make_layout(bA[:3])
   a6=cute.make_rmem_tensor(aE.shape,self.acc_dtype)
   aR=cute.make_rmem_tensor(aE.shape,self.c_dtype)
   aO=cute.size(a6)
   aN=1
   am=min(aN,aD)
   ay=pipeline.CooperativeGroup(pipeline.Agent.Thread,self.num_mma_threads)
   ah=pipeline.PipelineTmaStore.create(num_stages=self.epi_stage,producer_group=ay)
   while aj.is_valid_tile:
    Q=aj.tile_idx
    a4=bo[None,None,*Q]
    I.reset_count()
    N.reset_count()
    ae.fill(0.0)
    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE,True)
    cute.nvgpu.warpgroup.fence()
    for a5 in range(am):
     O.consumer_wait(I)
     for aA in cutlass.range_constexpr(aI):
      ag=(None,None,aA,I.index)
      cute.gemm(tiled_mma,ae,bD[ag],bM[ag],ae)
     cute.nvgpu.warpgroup.commit_group()
     I.advance()
    for a5 in range(am,aD):
     O.consumer_wait(I)
     for aA in cutlass.range_constexpr(aI):
      ag=(None,None,aA,I.index)
      cute.gemm(tiled_mma,ae,bD[ag],bM[ag],ae)
     cute.nvgpu.warpgroup.commit_group()
     cute.nvgpu.warpgroup.wait_group(aN)
     O.consumer_release(N)
     N.advance()
     I.advance()
    cute.nvgpu.warpgroup.wait_group(0)
    for a5 in range(am):
     O.consumer_release(N)
     N.advance()
    Y=cute.zipped_divide(a4,self.epi_tile)
    bI,bH=cute.nvgpu.cpasync.tma_partition(tma_atom_c,0,cute.make_layout(1),cute.group_modes(sC,0,2),Y)
    aH=cute.size(Y,mode=[1])
    aB=Y.shape[1]
    aQ=cute.make_layout(aB,stride=(aB[1],1))
    aJ=V.num_tiles_executed*aH
    for aS in cutlass.range_constexpr(aH):
     for bF in cutlass.range_constexpr(aO):
      a6[bF]=bE[aS*aO+bF]
     bG=a6.load()
     aR.store(bG.to(self.c_dtype))
     aP=(aJ+aS)%cute.size(bz,mode=[3])
     cute.copy(ap,aR,bz[None,None,None,aP])
     cute.arch.fence_proxy('async.shared',space='cta')
     self.epilog_sync_barrier.arrive_and_wait()
     a8=aQ.get_hier_coord(aS)
     if az==self.epi_store_warp_id:
      cute.copy(tma_atom_c,bI[None,aP],bH[None,a8])
      ah.producer_commit()
      ah.producer_acquire()
     self.epilog_sync_barrier.arrive_and_wait()
    V.advance_to_next_work()
    aj=V.get_current_work()
   ah.producer_tail()
 @staticmethod
 def _compute_stages(tile_shape_mnk:tuple[int,int,int],a_dtype:type[cutlass.Numeric],b_dtype:type[cutlass.Numeric],epi_tile:tuple[int,int],c_dtype:type[cutlass.Numeric],smem_capacity:int,occupancy:int)->tuple[int,int]:
  Y=cute.slice_(tile_shape_mnk,(None,0,None))
  Z=cute.slice_(tile_shape_mnk,(0,None,None))
  F=cute.size(Y)*a_dtype.width//8+cute.size(Z)*b_dtype.width//8
  N=cute.size(epi_tile)*c_dtype.width//8
  O=4
  Q=N*O
  I=1024
  V=(smem_capacity//occupancy-(I+Q))//F
  return(min(V,4),O)
 @staticmethod
 def _sm90_compute_tile_shape_or_override(tile_shape_mnk:tuple[int,int,int],element_type:type[cutlass.Numeric],is_cooperative:bool=False,epi_tile_override:Optional[tuple[int,int]]=None)->tuple[int,int]:
  if epi_tile_override is not None:
   return epi_tile_override
  if is_cooperative:
   F=min(128,cute.size(tile_shape_mnk,mode=[0]))
   I=min(32,cute.size(tile_shape_mnk,mode=[1]))
   return(F,I)
  else:
   N=64 if element_type.width==8 else 32
   F=min(64,cute.size(tile_shape_mnk,mode=[0]))
   I=min(N,cute.size(tile_shape_mnk,mode=[1]))
   return(F,I)
 @staticmethod
 def _make_smem_layouts(tile_shape_mnk:tuple[int,int,int],epi_tile:tuple[int,int],a_dtype:type[cutlass.Numeric],a_layout:utils.LayoutEnum,b_dtype:type[cutlass.Numeric],b_layout:utils.LayoutEnum,ab_stage:int,c_dtype:type[cutlass.Numeric],c_layout:utils.LayoutEnum,epi_stage:int)->tuple[cute.ComposedLayout,cute.ComposedLayout,cute.ComposedLayout]:
  aj=cute.slice_(tile_shape_mnk,(None,0,None))
  O=a_layout.sm90_mma_major_mode()==cute.nvgpu.warpgroup.OperandMajorMode.K
  V=b_layout.sm90_mma_major_mode()==cute.nvgpu.warpgroup.OperandMajorMode.K
  ae=tile_shape_mnk[2 if O else 0]
  Q=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(a_layout,a_dtype,ae),a_dtype)
  I=cute.tile_to_shape(Q,cute.append(aj,ab_stage),order=(0,1,2)if O else(1,0,2))
  ak=cute.slice_(tile_shape_mnk,(0,None,None))
  ag=tile_shape_mnk[2 if V else 1]
  Y=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(b_layout,b_dtype,ag),b_dtype)
  N=cute.tile_to_shape(Y,cute.append(ak,ab_stage),order=(0,1,2)if V else(1,0,2))
  al=epi_tile
  ah=epi_tile[1]if c_layout.is_n_major_c()else epi_tile[0]
  Z=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(c_layout,c_dtype,ah),c_dtype)
  F=cute.tile_to_shape(Z,cute.append(al,epi_stage),order=(1,0,2)if c_layout.is_m_major_c()else(0,1,2))
  return(I,N,F)
 @staticmethod
 def _compute_grid(c:cute.Tensor,tile_shape_mnk:tuple[int,int,int],cluster_shape_mn:tuple[int,int],swizzle_size:int,raster_along_m:bool,max_active_clusters:cutlass.Constexpr)->tuple[int,int,int]:
  O=cute.slice_(tile_shape_mnk,(None,None,0))
  V=cute.zipped_divide(c,tiler=O)
  N=V[0,(None,None,None)].shape
  I=(*cluster_shape_mn,1)
  F=utils.PersistentTileSchedulerParams(N,I,swizzle_size,raster_along_m)
  Q=utils.StaticPersistentTileScheduler.get_grid_shape(F,max_active_clusters)
  return(F,Q)
 @staticmethod
 def _make_tma_store_atoms_and_tensors(tensor_c:cute.Tensor,epi_smem_layout_staged:cute.ComposedLayout,epi_tile:tuple[int,int])->tuple[cute.CopyAtom,cute.Tensor]:
  F=cute.slice_(epi_smem_layout_staged,(None,None,0))
  N,I=cute.nvgpu.cpasync.make_tiled_tma_atom(cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),tensor_c,F,epi_tile)
  return(N,I)
 @staticmethod
 def _make_tma_atoms_and_tensors(tensor:cute.Tensor,smem_layout_staged:cute.ComposedLayout,smem_tile:tuple[int,int],mcast_dim:int)->tuple[cute.CopyAtom,cute.Tensor]:
  O=cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()if mcast_dim==1 else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
  F=cute.slice_(smem_layout_staged,(None,None,0))
  N,I=cute.nvgpu.cpasync.make_tiled_tma_atom(O,tensor,F,smem_tile,num_multicast=mcast_dim)
  return(N,I)
 @staticmethod
 def is_valid_dtypes(a_dtype:Type[cutlass.Numeric],b_dtype:Type[cutlass.Numeric],acc_dtype:Type[cutlass.Numeric],c_dtype:Type[cutlass.Numeric],a_major:str,b_major:str)->bool:
  F=True
  I={cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2,cutlass.Uint8,cutlass.Int8}
  if a_dtype not in I:
   F=False
  if b_dtype not in I:
   F=False
  if a_dtype.width==16 and a_dtype!=b_dtype:
   F=False
  if a_dtype.width!=b_dtype.width:
   F=False
  if not a_dtype.is_same_kind(b_dtype):
   F=False
  if a_dtype.width==8 and a_major!='k'or(b_dtype.width==8 and b_major!='k'):
   F=False
  N={cutlass.Float32:{cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Float16:{cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Int32:{cutlass.Uint8,cutlass.Int8}}
  if a_dtype not in N[acc_dtype]:
   F=False
  O={cutlass.Float32:{cutlass.Float32,cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Float16:{cutlass.Float32,cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Int32:{cutlass.Float32,cutlass.Float16,cutlass.Int32,cutlass.Int8,cutlass.Uint8}}
  if c_dtype not in O[acc_dtype]:
   F=False
  return F
 @staticmethod
 def is_valid_tensor_alignment(m:int,n:int,k:int,l:int,ab_dtype:Type[cutlass.Numeric],c_dtype:Type[cutlass.Numeric],a_major:str,b_major:str,c_major:str)->bool:
  F=True
  def check_contigous_16B_alignment(dtype,is_mode0_major,tensor_shape):
   N=0 if is_mode0_major else 1
   I=tensor_shape[N]
   F=16*8//dtype.width
   return I%F==0
  if not check_contigous_16B_alignment(ab_dtype,a_major=='m',(m,k,l))or not check_contigous_16B_alignment(ab_dtype,b_major=='n',(n,k,l))or(not check_contigous_16B_alignment(c_dtype,c_major=='m',(m,n,l))):
   F=False
  return F
@cute.kernel
def _uG(partials:cute.Tensor,output:cute.Tensor):
 _H(True)
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 Q,_,_=cute.arch.thread_idx()
 O,_,_=cute.arch.block_idx()
 F=O*128+Q
 if F<cute.size(output):
  I=cutlass.Float32(0.0)
  for N in cutlass.range(cute.size(partials,mode=[0]),unroll_full=True):
   I+=partials[N,F]
  output[F]=I.to(cutlass.BFloat16)
@cute.jit
def _uH(partials:cute.Tensor,output:cute.Tensor,stream:cuda.CUstream):
 _uG(partials,output).launch(use_pdl=True,grid=((cute.size(output)+127)//128,1,1),block=(128,1,1),stream=stream)
def _BR(weight,m=None,n=None,k=None):
 m=128 if m is None else int(m)
 n=8192 if n is None else int(n)
 k=1024 if k is None else int(k)
 if m<1 or n<1 or n>weight.shape[0]or(k!=weight.shape[1]):
  raise ValueError('invalid projection dimensions')
 if weight.dtype!=torch.bfloat16 or not weight.is_cuda:
  raise TypeError('this projection requires CUDA BF16 weights')
 if n%8 or k%8:
  raise ValueError('TMA contiguous dimensions must be aligned to 16 bytes')
 split=1 if k%(1*8)==0 else 1
 kp=k//split
 row_major_output=m%8==0
 prepared_weight=weight[:n].contiguous()
 Q=prepared_weight.as_strided((n,kp,split),(k,1,kp))
 cute_weight=from_dlpack(Q,assumed_align=16)
 O=torch.zeros((m,k),device=weight.device,dtype=torch.bfloat16)
 F=torch.empty((split,n,m)if row_major_output else(split,m,n),device=weight.device,dtype=torch.float32 if split>1 else torch.bfloat16)
 I=torch.empty((m,n),device=weight.device,dtype=torch.bfloat16)
 cx=from_dlpack(O.as_strided((m,kp,split),(k,1,kp)),assumed_align=16)
 cp=from_dlpack(F.permute(1,2,0)if row_major_output else F.permute(2,1,0),assumed_align=16)
 V=_lq(cutlass.Float32,(64,128),(1,1),1,True)
 stream=cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
 N=cutlass.utils.HardwareInfo().get_max_active_clusters(1)*1
 compiled=cute.compile(V,cute_weight,cx,cp,N,stream)
 compiled(cute_weight,cx,cp,stream)
 reduce_compiled=None
 if split>1:
  reduce_compiled=cute.compile(_uH,from_dlpack(F.view(split,m*n),assumed_align=16),from_dlpack(I.view(-1),assumed_align=16),stream)
  reduce_compiled(from_dlpack(F.view(split,m*n),assumed_align=16),from_dlpack(I.view(-1),assumed_align=16),stream)
 def runner(x):
  if tuple(x.shape)!=(m,k)or x.dtype!=torch.bfloat16 or x.device!=prepared_weight.device:
   raise ValueError('input does not match this prepared projection')
  x=x.contiguous()
  Q=from_dlpack(x.as_strided((m,kp,split),(k,1,kp)),assumed_align=16)
  F=torch.empty((split,n,m)if row_major_output else(split,m,n),device=x.device,dtype=torch.float32 if split>1 else torch.bfloat16)
  O=from_dlpack(F.permute(1,2,0)if row_major_output else F.permute(2,1,0),assumed_align=16)
  I=cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
  compiled(cute_weight,Q,O,I)
  if split==1:
   return F[0].T if row_major_output else F[0]
  N=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
  reduce_compiled(from_dlpack(F.view(split,m*n),assumed_align=16),from_dlpack(N.view(-1),assumed_align=16),I)
  return N
 runner.tuning={'tile':(64,128),'cluster':(1,1),'stage_cap':4,'swap':True,'split':split,'ab_stage':V.ab_stage,'epi_stage':V.epi_stage}
 return runner
class _lr:
 def __init__(self,acc_dtype:type[cutlass.Numeric],tile_shape_mn:tuple[int,int],cluster_shape_mn:tuple[int,int],swizzle_size:int,raster_along_m:bool):
  self.acc_dtype=acc_dtype
  self.cluster_shape_mn=cluster_shape_mn
  self.swizzle_size=swizzle_size
  self.raster_along_m=raster_along_m
  self.mma_inst_shape_mn=None
  self.tile_shape_mnk=(*tile_shape_mn,1)
  self.atom_layout_mnk=(2,1,1)if self.tile_shape_mnk[0]>64 and self.tile_shape_mnk[1]>128 else(1,1,1)
  self.num_mcast_ctas_a=None
  self.num_mcast_ctas_b=None
  self.is_a_mcast=False
  self.is_b_mcast=False
  self.tiled_mma=None
  self.occupancy=1
  self.num_dma_warp_groups=1
  self.num_mma_warp_groups=math.prod(self.atom_layout_mnk)
  self.num_warps_per_warp_group=4
  self.num_threads_per_warp_group=self.num_warps_per_warp_group*32
  self.threads_per_cta=(self.num_dma_warp_groups+self.num_mma_warp_groups)*self.num_threads_per_warp_group
  self.load_warp_id=0
  self.epi_store_warp_id=self.num_dma_warp_groups*self.num_warps_per_warp_group
  self.load_register_requirement=40
  self.mma_register_requirement=232
  self.smem_capacity=utils.get_smem_capacity_in_bytes('sm_90')
  self.ab_stage=None
  self.epi_stage=None
  self.a_smem_layout_staged=None
  self.b_smem_layout_staged=None
  self.epi_smem_layout_staged=None
  self.epi_tile=None
  self.shared_storage=None
  self.buffer_align_bytes=1024
  self.num_mma_threads=self.num_mma_warp_groups*self.num_threads_per_warp_group
  self.epilog_sync_barrier=pipeline.NamedBarrier(barrier_id=1,num_threads=self.num_mma_threads)
 def _setup_attributes(self):
  if self.tile_shape_mnk[0]not in[64,128]:
   raise ValueError('CTA tile shape M must be 64/128')
  if self.tile_shape_mnk[1]not in[64,128,256]:
   raise ValueError('CTA tile shape N must be 64/128/256')
  self.tiled_mma=sm90_utils.make_trivial_tiled_mma(self.a_dtype,self.b_dtype,self.a_layout.sm90_mma_major_mode(),self.b_layout.sm90_mma_major_mode(),self.acc_dtype,self.atom_layout_mnk,tiler_mn=(64,self.tile_shape_mnk[1]))
  F=cute.size(self.tiled_mma.shape_mnk,mode=[2])
  I=4
  self.tile_shape_mnk=(self.tile_shape_mnk[0],self.tile_shape_mnk[1],F*I)
  self.cta_layout_mnk=cute.make_layout((*self.cluster_shape_mn,1))
  self.num_mcast_ctas_a=self.cluster_shape_mn[1]
  self.num_mcast_ctas_b=self.cluster_shape_mn[0]
  self.is_a_mcast=self.num_mcast_ctas_a>1
  self.is_b_mcast=self.num_mcast_ctas_b>1
  N=self.atom_layout_mnk==(2,1,1)
  self.epi_tile=self._sm90_compute_tile_shape_or_override(self.tile_shape_mnk,self.c_dtype,is_cooperative=N)
  self.ab_stage,self.epi_stage=self._compute_stages(self.tile_shape_mnk,self.a_dtype,self.b_dtype,self.epi_tile,self.c_dtype,self.smem_capacity,self.occupancy)
  self.a_smem_layout_staged,self.b_smem_layout_staged,self.epi_smem_layout_staged=self._make_smem_layouts(self.tile_shape_mnk,self.epi_tile,self.a_dtype,self.a_layout,self.b_dtype,self.b_layout,self.ab_stage,self.c_dtype,self.c_layout,self.epi_stage)
 @cute.jit
 def __call__(self,a:cute.Tensor,b:cute.Tensor,c:cute.Tensor,max_active_clusters:cutlass.Constexpr,stream:cuda.CUstream):
  self.a_dtype=a.element_type
  self.b_dtype=b.element_type
  self.c_dtype=c.element_type
  self.a_layout=utils.LayoutEnum.from_tensor(a)
  self.b_layout=utils.LayoutEnum.from_tensor(b)
  self.c_layout=utils.LayoutEnum.from_tensor(c)
  if cutlass.const_expr(self.a_dtype.width==16 and self.a_dtype!=self.b_dtype):
   raise TypeError(f'Type mismatch: {self.a_dtype} != {self.b_dtype}')
  if cutlass.const_expr(self.a_dtype.width!=self.b_dtype.width):
   raise TypeError(f'Type width mismatch: {self.a_dtype.width} != {self.b_dtype.width}')
  if cutlass.const_expr(self.a_dtype.width!=16 and self.a_dtype.width!=8):
   raise TypeError('a_dtype should be float16, float8, or int8 ')
  self._setup_attributes()
  Q,I=self._make_tma_atoms_and_tensors(a,self.a_smem_layout_staged,(self.tile_shape_mnk[0],self.tile_shape_mnk[2]),self.cluster_shape_mn[1])
  V,N=self._make_tma_atoms_and_tensors(b,self.b_smem_layout_staged,(self.tile_shape_mnk[1],self.tile_shape_mnk[2]),self.cluster_shape_mn[0])
  Y,O=self._make_tma_store_atoms_and_tensors(c,self.epi_smem_layout_staged,self.epi_tile)
  F,Z=self._compute_grid(c,self.tile_shape_mnk,self.cluster_shape_mn,self.swizzle_size,self.raster_along_m,max_active_clusters)
  @cute.struct
  class SharedStorage:
   mainloop_pipeline_array_ptr:cute.struct.MemRange[cutlass.Int64,self.ab_stage*2]
   sA:cute.struct.Align[cute.struct.MemRange[self.a_dtype,cute.cosize(self.a_smem_layout_staged)],self.buffer_align_bytes]
   sB:cute.struct.Align[cute.struct.MemRange[self.b_dtype,cute.cosize(self.b_smem_layout_staged)],self.buffer_align_bytes]
   sC:cute.struct.Align[cute.struct.MemRange[self.c_dtype,cute.cosize(self.epi_smem_layout_staged)],self.buffer_align_bytes]
  self.shared_storage=SharedStorage
  self.kernel(Q,I,V,N,Y,O,self.tiled_mma,self.cta_layout_mnk,self.a_smem_layout_staged,self.b_smem_layout_staged,self.epi_smem_layout_staged,F).launch(use_pdl=True,grid=Z,block=[self.threads_per_cta,1,1],cluster=(*self.cluster_shape_mn,1),min_blocks_per_mp=1,stream=stream)
  return
 @cute.kernel
 def kernel(self,tma_atom_a:cute.CopyAtom,mA_mkl:cute.Tensor,tma_atom_b:cute.CopyAtom,mB_nkl:cute.Tensor,tma_atom_c:cute.CopyAtom,mC_mnl:cute.Tensor,tiled_mma:cute.TiledMma,cta_layout_mnk:cute.Layout,a_smem_layout_staged:cute.ComposedLayout,b_smem_layout_staged:cute.ComposedLayout,epi_smem_layout_staged:cute.ComposedLayout,tile_sched_params:utils.PersistentTileSchedulerParams):
  _H()
  cute.arch.griddepcontrol_launch_dependents()
  bT,_,_=cute.arch.thread_idx()
  aB=cute.arch.warp_idx()
  aB=cute.arch.make_warp_uniform(aB)
  if aB==0:
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_c)
  aH=cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
  ae=cta_layout_mnk.get_flat_coord(aH)
  an=cute.make_layout_image_mask(cta_layout_mnk,ae,mode=1)
  az=cute.make_layout_image_mask(cta_layout_mnk,ae,mode=0)
  an=an if self.is_a_mcast else 0
  az=az if self.is_b_mcast else 0
  aX=cute.slice_(a_smem_layout_staged,(None,None,0))
  aY=cute.slice_(b_smem_layout_staged,(None,None,0))
  aW=cute.size_in_bytes(self.a_dtype,aX)+cute.size_in_bytes(self.b_dtype,aY)
  bX=cutlass.utils.SmemAllocator()
  aM=bX.allocate(self.shared_storage)
  au=aM.mainloop_pipeline_array_ptr.data_ptr()
  al=pipeline.CooperativeGroup(pipeline.Agent.Thread)
  ba=self.num_mcast_ctas_a+self.num_mcast_ctas_b-1
  aG=ba*self.num_mma_warp_groups*self.num_warps_per_warp_group
  ak=pipeline.CooperativeGroup(pipeline.Agent.Thread,aG)
  N=pipeline.PipelineTmaAsync.create(barrier_storage=au,num_stages=self.ab_stage,producer_group=al,consumer_group=ak,tx_count=aW,cta_layout_vmnk=cute.make_layout((1,*cta_layout_mnk.shape)),defer_sync=True)
  pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn,is_relaxed=True)
  sA=aM.sA.get_tensor(a_smem_layout_staged.outer,swizzle=a_smem_layout_staged.inner)
  sB=aM.sB.get_tensor(b_smem_layout_staged.outer,swizzle=b_smem_layout_staged.inner)
  sC=aM.sC.get_tensor(epi_smem_layout_staged.outer,swizzle=epi_smem_layout_staged.inner)
  bo=cute.local_tile(mA_mkl,cute.slice_(self.tile_shape_mnk,(None,0,None)),(None,None,None))
  bM=cute.local_tile(mB_nkl,cute.slice_(self.tile_shape_mnk,(0,None,None)),(None,None,None))
  br=cute.local_tile(mC_mnl,cute.slice_(self.tile_shape_mnk,(None,None,0)),(None,None,None))
  a4=cute.make_layout(cute.slice_(cta_layout_mnk,(0,None,0)).shape)
  bd=ae[1]
  bQ,bO=cute.nvgpu.cpasync.tma_partition(tma_atom_a,bd,a4,cute.group_modes(sA,0,2),cute.group_modes(bo,0,2))
  a5=cute.make_layout(cute.slice_(cta_layout_mnk,(None,0,0)).shape)
  bi=ae[0]
  bZ,bY=cute.nvgpu.cpasync.tma_partition(tma_atom_b,bi,a5,cute.group_modes(sB,0,2),cute.group_modes(bM,0,2))
  aE=cute.arch.make_warp_uniform(bT//self.num_threads_per_warp_group)
  ap=cute.make_layout(self.num_mma_warp_groups,stride=self.num_threads_per_warp_group)
  aV=tiled_mma.get_slice(ap(aE-self.num_dma_warp_groups))
  b5=aV.partition_A(sA)
  b6=aV.partition_B(sB)
  bF=tiled_mma.make_fragment_A(b5)
  bS=tiled_mma.make_fragment_B(b6)
  b3=aV.partition_C(br)
  bh=b3.shape[:3]
  ag=cute.make_rmem_tensor(bh,self.acc_dtype)
  ay=cute.size(bo,mode=[3])
  pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
  ax=aE<self.num_dma_warp_groups
  if ax:
   cute.arch.setmaxregister_decrease(self.load_register_requirement)
  if aB==self.load_warp_id:
   V=utils.StaticPersistentTileScheduler.create(tile_sched_params,cute.arch.block_idx(),cute.arch.grid_dim())
   Y=V.initial_work_tile_info()
   F=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer,self.ab_stage)
   bN=cutlass.min(ay,self.ab_stage)
   if Y.is_valid_tile:
    bV=Y.tile_idx
    bD=bO[None,bV[0],None,bV[2]]
    aw=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer,self.ab_stage)
    for b9 in range(bN):
     N.producer_acquire(aw)
     cute.copy(tma_atom_a,bD[None,aw.count],bQ[None,aw.index],tma_bar_ptr=N.producer_get_barrier(aw),mcast_mask=an)
     aw.advance()
   cute.arch.griddepcontrol_wait()
   bI=cutlass.Int32(1)
   while Y.is_valid_tile:
    Q=Y.tile_idx
    bC=bO[None,Q[0],None,Q[2]]
    bE=bY[None,Q[1],None,Q[2]]
    F.reset_count()
    for aS in range(ay):
     bU=cutlass.Int32(bI!=0)&cutlass.Int32(aS<bN)
     if bU==0:
      N.producer_acquire(F)
     bP=bC[None,F.count]
     bu=bQ[None,F.index]
     bR=bE[None,F.count]
     bz=bZ[None,F.index]
     if bU==0:
      cute.copy(tma_atom_a,bP,bu,tma_bar_ptr=N.producer_get_barrier(F),mcast_mask=an)
     cute.copy(tma_atom_b,bR,bz,tma_bar_ptr=N.producer_get_barrier(F),mcast_mask=az)
     N.producer_commit(F)
     F.advance()
    bI=cutlass.Int32(0)
    V.advance_to_next_work()
    Y=V.get_current_work()
   N.producer_tail(F)
  if not ax:
   cute.arch.setmaxregister_increase(self.mma_register_requirement)
   V=utils.StaticPersistentTileScheduler.create(tile_sched_params,cute.arch.block_idx(),cute.arch.grid_dim())
   Y=V.initial_work_tile_info()
   I=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer,self.ab_stage)
   O=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer,self.ab_stage)
   aJ=cute.size(bF,mode=[2])
   aZ=sm90_utils.sm90_get_smem_store_op(self.c_layout,elem_ty_d=self.c_dtype,elem_ty_acc=self.acc_dtype)
   a8=cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(),4),self.c_dtype)
   aN=cute.make_tiled_copy_C_atom(a8,tiled_mma)
   aq=cute.make_tiled_copy_S(aZ,aN)
   aL=aq.get_slice(bT-self.num_dma_warp_groups*self.num_threads_per_warp_group)
   bA=aL.partition_D(sC)
   bG=aq.retile(ag)
   bB=cute.shape(aL.partition_S(sC))
   aF=cute.make_layout(bB[:3])
   a7=cute.make_rmem_tensor(aF.shape,self.acc_dtype)
   aT=cute.make_rmem_tensor(aF.shape,self.c_dtype)
   aP=cute.size(a7)
   aO=1
   am=min(aO,ay)
   aA=pipeline.CooperativeGroup(pipeline.Agent.Thread,self.num_mma_threads)
   aj=pipeline.PipelineTmaStore.create(num_stages=self.epi_stage,producer_group=aA)
   while Y.is_valid_tile:
    Q=Y.tile_idx
    a6=br[None,None,*Q]
    I.reset_count()
    O.reset_count()
    ag.fill(0.0)
    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE,True)
    cute.nvgpu.warpgroup.fence()
    for aS in range(am):
     N.consumer_wait(I)
     for aC in cutlass.range_constexpr(aJ):
      ah=(None,None,aC,I.index)
      cute.gemm(tiled_mma,ag,bF[ah],bS[ah],ag)
     cute.nvgpu.warpgroup.commit_group()
     I.advance()
    for aS in range(am,ay):
     N.consumer_wait(I)
     for aC in cutlass.range_constexpr(aJ):
      ah=(None,None,aC,I.index)
      cute.gemm(tiled_mma,ag,bF[ah],bS[ah],ag)
     cute.nvgpu.warpgroup.commit_group()
     cute.nvgpu.warpgroup.wait_group(aO)
     N.consumer_release(O)
     O.advance()
     I.advance()
    cute.nvgpu.warpgroup.wait_group(0)
    for aS in range(am):
     N.consumer_release(O)
     O.advance()
    Z=cute.zipped_divide(a6,self.epi_tile)
    bL,bK=cute.nvgpu.cpasync.tma_partition(tma_atom_c,0,cute.make_layout(1),cute.group_modes(sC,0,2),Z)
    aI=cute.size(Z,mode=[1])
    aD=Z.shape[1]
    aR=cute.make_layout(aD,stride=(aD[1],1))
    aK=V.num_tiles_executed*aI
    for aU in cutlass.range_constexpr(aI):
     for bH in cutlass.range_constexpr(aP):
      a7[bH]=bG[aU*aP+bH]
     bJ=a7.load()
     aT.store(bJ.to(self.c_dtype))
     aQ=(aK+aU)%cute.size(bA,mode=[3])
     cute.copy(aq,aT,bA[None,None,None,aQ])
     cute.arch.fence_proxy('async.shared',space='cta')
     self.epilog_sync_barrier.arrive_and_wait()
     a9=aR.get_hier_coord(aU)
     if aB==self.epi_store_warp_id:
      cute.copy(tma_atom_c,bL[None,aQ],bK[None,a9])
      aj.producer_commit()
      aj.producer_acquire()
     self.epilog_sync_barrier.arrive_and_wait()
    V.advance_to_next_work()
    Y=V.get_current_work()
   aj.producer_tail()
 @staticmethod
 def _compute_stages(tile_shape_mnk:tuple[int,int,int],a_dtype:type[cutlass.Numeric],b_dtype:type[cutlass.Numeric],epi_tile:tuple[int,int],c_dtype:type[cutlass.Numeric],smem_capacity:int,occupancy:int)->tuple[int,int]:
  Y=cute.slice_(tile_shape_mnk,(None,0,None))
  Z=cute.slice_(tile_shape_mnk,(0,None,None))
  F=cute.size(Y)*a_dtype.width//8+cute.size(Z)*b_dtype.width//8
  N=cute.size(epi_tile)*c_dtype.width//8
  O=4
  Q=N*O
  I=1024
  V=(smem_capacity//occupancy-(I+Q))//F
  return(min(V,5),O)
 @staticmethod
 def _sm90_compute_tile_shape_or_override(tile_shape_mnk:tuple[int,int,int],element_type:type[cutlass.Numeric],is_cooperative:bool=False,epi_tile_override:Optional[tuple[int,int]]=None)->tuple[int,int]:
  if epi_tile_override is not None:
   return epi_tile_override
  if is_cooperative:
   F=min(128,cute.size(tile_shape_mnk,mode=[0]))
   I=min(32,cute.size(tile_shape_mnk,mode=[1]))
   return(F,I)
  else:
   N=64 if element_type.width==8 else 32
   F=min(64,cute.size(tile_shape_mnk,mode=[0]))
   I=min(N,cute.size(tile_shape_mnk,mode=[1]))
   return(F,I)
 @staticmethod
 def _make_smem_layouts(tile_shape_mnk:tuple[int,int,int],epi_tile:tuple[int,int],a_dtype:type[cutlass.Numeric],a_layout:utils.LayoutEnum,b_dtype:type[cutlass.Numeric],b_layout:utils.LayoutEnum,ab_stage:int,c_dtype:type[cutlass.Numeric],c_layout:utils.LayoutEnum,epi_stage:int)->tuple[cute.ComposedLayout,cute.ComposedLayout,cute.ComposedLayout]:
  aj=cute.slice_(tile_shape_mnk,(None,0,None))
  O=a_layout.sm90_mma_major_mode()==cute.nvgpu.warpgroup.OperandMajorMode.K
  V=b_layout.sm90_mma_major_mode()==cute.nvgpu.warpgroup.OperandMajorMode.K
  ae=tile_shape_mnk[2 if O else 0]
  Q=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(a_layout,a_dtype,ae),a_dtype)
  I=cute.tile_to_shape(Q,cute.append(aj,ab_stage),order=(0,1,2)if O else(1,0,2))
  ak=cute.slice_(tile_shape_mnk,(0,None,None))
  ag=tile_shape_mnk[2 if V else 1]
  Y=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(b_layout,b_dtype,ag),b_dtype)
  N=cute.tile_to_shape(Y,cute.append(ak,ab_stage),order=(0,1,2)if V else(1,0,2))
  al=epi_tile
  ah=epi_tile[1]if c_layout.is_n_major_c()else epi_tile[0]
  Z=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(c_layout,c_dtype,ah),c_dtype)
  F=cute.tile_to_shape(Z,cute.append(al,epi_stage),order=(1,0,2)if c_layout.is_m_major_c()else(0,1,2))
  return(I,N,F)
 @staticmethod
 def _compute_grid(c:cute.Tensor,tile_shape_mnk:tuple[int,int,int],cluster_shape_mn:tuple[int,int],swizzle_size:int,raster_along_m:bool,max_active_clusters:cutlass.Constexpr)->tuple[int,int,int]:
  O=cute.slice_(tile_shape_mnk,(None,None,0))
  V=cute.zipped_divide(c,tiler=O)
  N=V[0,(None,None,None)].shape
  I=(*cluster_shape_mn,1)
  F=utils.PersistentTileSchedulerParams(N,I,swizzle_size,raster_along_m)
  Q=utils.StaticPersistentTileScheduler.get_grid_shape(F,max_active_clusters)
  return(F,Q)
 @staticmethod
 def _make_tma_store_atoms_and_tensors(tensor_c:cute.Tensor,epi_smem_layout_staged:cute.ComposedLayout,epi_tile:tuple[int,int])->tuple[cute.CopyAtom,cute.Tensor]:
  F=cute.slice_(epi_smem_layout_staged,(None,None,0))
  N,I=cute.nvgpu.cpasync.make_tiled_tma_atom(cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),tensor_c,F,epi_tile)
  return(N,I)
 @staticmethod
 def _make_tma_atoms_and_tensors(tensor:cute.Tensor,smem_layout_staged:cute.ComposedLayout,smem_tile:tuple[int,int],mcast_dim:int)->tuple[cute.CopyAtom,cute.Tensor]:
  O=cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()if mcast_dim==1 else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
  F=cute.slice_(smem_layout_staged,(None,None,0))
  N,I=cute.nvgpu.cpasync.make_tiled_tma_atom(O,tensor,F,smem_tile,num_multicast=mcast_dim)
  return(N,I)
 @staticmethod
 def is_valid_dtypes(a_dtype:Type[cutlass.Numeric],b_dtype:Type[cutlass.Numeric],acc_dtype:Type[cutlass.Numeric],c_dtype:Type[cutlass.Numeric],a_major:str,b_major:str)->bool:
  F=True
  I={cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2,cutlass.Uint8,cutlass.Int8}
  if a_dtype not in I:
   F=False
  if b_dtype not in I:
   F=False
  if a_dtype.width==16 and a_dtype!=b_dtype:
   F=False
  if a_dtype.width!=b_dtype.width:
   F=False
  if not a_dtype.is_same_kind(b_dtype):
   F=False
  if a_dtype.width==8 and a_major!='k'or(b_dtype.width==8 and b_major!='k'):
   F=False
  N={cutlass.Float32:{cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Float16:{cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Int32:{cutlass.Uint8,cutlass.Int8}}
  if a_dtype not in N[acc_dtype]:
   F=False
  O={cutlass.Float32:{cutlass.Float32,cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Float16:{cutlass.Float32,cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Int32:{cutlass.Float32,cutlass.Float16,cutlass.Int32,cutlass.Int8,cutlass.Uint8}}
  if c_dtype not in O[acc_dtype]:
   F=False
  return F
 @staticmethod
 def is_valid_tensor_alignment(m:int,n:int,k:int,l:int,ab_dtype:Type[cutlass.Numeric],c_dtype:Type[cutlass.Numeric],a_major:str,b_major:str,c_major:str)->bool:
  F=True
  def check_contigous_16B_alignment(dtype,is_mode0_major,tensor_shape):
   N=0 if is_mode0_major else 1
   I=tensor_shape[N]
   F=16*8//dtype.width
   return I%F==0
  if not check_contigous_16B_alignment(ab_dtype,a_major=='m',(m,k,l))or not check_contigous_16B_alignment(ab_dtype,b_major=='n',(n,k,l))or(not check_contigous_16B_alignment(c_dtype,c_major=='m',(m,n,l))):
   F=False
  return F
@cute.kernel
def _uI(partials:cute.Tensor,output:cute.Tensor):
 _H()
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 Q,_,_=cute.arch.thread_idx()
 O,_,_=cute.arch.block_idx()
 F=O*128+Q
 if F<cute.size(output):
  I=cutlass.Float32(0.0)
  for N in cutlass.range(cute.size(partials,mode=[0]),unroll_full=True):
   I+=partials[N,F]
  output[F]=I.to(cutlass.BFloat16)
@cute.jit
def _uJ(partials:cute.Tensor,output:cute.Tensor,stream:cuda.CUstream):
 _uI(partials,output).launch(use_pdl=True,grid=((cute.size(output)+127)//128,1,1),block=(128,1,1),stream=stream)
def _BS(weight,m=None,n=None,k=None):
 m=256 if m is None else int(m)
 n=8192 if n is None else int(n)
 k=1024 if k is None else int(k)
 if m<1 or n<1 or n>weight.shape[0]or(k!=weight.shape[1]):
  raise ValueError('invalid projection dimensions')
 if weight.dtype!=torch.bfloat16 or not weight.is_cuda:
  raise TypeError('this projection requires CUDA BF16 weights')
 if n%8 or k%8:
  raise ValueError('TMA contiguous dimensions must be aligned to 16 bytes')
 split=1 if k%(1*8)==0 else 1
 kp=k//split
 prepared_weight=weight[:n].contiguous()
 Q=prepared_weight.as_strided((n,kp,split),(k,1,kp))
 cute_weight=from_dlpack(Q,assumed_align=16)
 O=torch.zeros((m,k),device=weight.device,dtype=torch.bfloat16)
 F=torch.empty((split,m,n),device=weight.device,dtype=torch.float32 if split>1 else torch.bfloat16)
 I=torch.empty((m,n),device=weight.device,dtype=torch.bfloat16)
 cx=from_dlpack(O.as_strided((m,kp,split),(k,1,kp)),assumed_align=16)
 cp=from_dlpack(F.permute(2,1,0),assumed_align=16)
 V=_lr(cutlass.Float32,(64,256),(1,1),1,True)
 stream=cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
 N=cutlass.utils.HardwareInfo().get_max_active_clusters(1)*1
 compiled=cute.compile(V,cute_weight,cx,cp,N,stream)
 compiled(cute_weight,cx,cp,stream)
 reduce_compiled=None
 if split>1:
  reduce_compiled=cute.compile(_uJ,from_dlpack(F.view(split,m*n),assumed_align=16),from_dlpack(I.view(-1),assumed_align=16),stream)
  reduce_compiled(from_dlpack(F.view(split,m*n),assumed_align=16),from_dlpack(I.view(-1),assumed_align=16),stream)
 def runner(x):
  if tuple(x.shape)!=(m,k)or x.dtype!=torch.bfloat16 or x.device!=prepared_weight.device:
   raise ValueError('input does not match this prepared projection')
  x=x.contiguous()
  Q=from_dlpack(x.as_strided((m,kp,split),(k,1,kp)),assumed_align=16)
  F=torch.empty((split,m,n),device=x.device,dtype=torch.float32 if split>1 else torch.bfloat16)
  O=from_dlpack(F.permute(2,1,0),assumed_align=16)
  I=cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
  compiled(cute_weight,Q,O,I)
  if split==1:
   return F[0]
  N=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
  reduce_compiled(from_dlpack(F.view(split,m*n),assumed_align=16),from_dlpack(N.view(-1),assumed_align=16),I)
  return N
 runner.tuning={'tile':(64,256),'cluster':(1,1),'stage_cap':5,'swap':True,'split':split,'ab_stage':V.ab_stage,'epi_stage':V.epi_stage}
 return runner
from cutlass._mlir.dialects import nvvm as pooler_m128_nvvm
from cutlass.cute.nvgpu import cpasync as pooler_m128_cpasync
@qkv_gate_m128_dsl_user_op
def _fT(ptr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(o_m008_ir.Type.parse('!llvm.struct<(i32,i32,i32,i32)>'),[ptr.toint(loc=loc,ip=ip).ir_value(loc=loc,ip=ip)],'ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,r',has_side_effects=True,loc=loc,ip=ip)
 return tuple((cutlass.Uint32(qkv_gate_m128_llvm.extractvalue(cutlass.Uint32.mlir_type,F,[i],loc=loc,ip=ip))for i in range(4)))
@qkv_gate_m128_dsl_user_op
def _j9(a,b,selector,*,loc=None,ip=None):
 return cutlass.Uint32(qkv_gate_m128_llvm.inline_asm(cutlass.Uint32.mlir_type,[cutlass.Uint32(v).ir_value(loc=loc,ip=ip)for v in(a,b,selector)],'prmt.b32 $0,$1,$2,$3;','=r,r,r,r',loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _xi(v,*,loc=None,ip=None):
 return cutlass.Int32(qkv_gate_m128_llvm.bitcast(cutlass.Int32.mlir_type,v.ir_value(loc=loc,ip=ip),loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _x9(dst,src,bar,bytes,*,loc=None,ip=None):
 pooler_m128_nvvm.cp_async_bulk_shared_cluster_global(dst.to_llvm_ptr(loc=loc,ip=ip),src.to_llvm_ptr(loc=loc,ip=ip),bar.to_llvm_ptr(loc=loc,ip=ip),cutlass.Int32(bytes).ir_value(loc=loc,ip=ip),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _f6(bar,count,*,loc=None,ip=None):
 pooler_m128_nvvm.barrier(barrier_id=cutlass.Int32(bar).ir_value(loc=loc,ip=ip),number_of_threads=cutlass.Int32(count).ir_value(loc=loc,ip=ip),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _xj(a0,a1,a2,a3,desc,acc,*,loc=None,ip=None):
 I=len(acc)
 Z=I*2
 N=[cutlass.Uint32(v).ir_value(loc=loc,ip=ip)for v in(a0,a1,a2,a3)]
 N.append(cutlass.Uint64(desc).ir_value(loc=loc,ip=ip))
 N+=[v.ir_value(loc=loc,ip=ip)for v in acc]
 Y='{'+','.join(('$'+str(i)for i in range(I)))+'}'
 a='{'+','.join(('$'+str(I+i)for i in range(4)))+'}'
 V='wgmma.mma_async.sync.aligned.m64n'+str(Z)+'k16.f32.bf16.bf16 '+Y+', '+a+', $'+str(I+4)+', 1, 1, 1, 0;'
 F=','.join(['=f']*I+['r']*4+['l']+[str(i)for i in range(I)])
 O=qkv_gate_m128_llvm.inline_asm(o_m008_ir.Type.parse('!llvm.struct<('+','.join(['f32']*I)+')>'),N,V,F,has_side_effects=True,loc=loc,ip=ip)
 return tuple((cutlass.Float32(qkv_gate_m128_llvm.extractvalue(cutlass.Float32.mlir_type,O,[i],loc=loc,ip=ip))for i in range(I)))
@qkv_gate_m128_dsl_user_op
def _fh(v,*,loc=None,ip=None):
 F=type(v)
 return F(qkv_gate_m128_llvm.inline_asm(F.mlir_type,[v.ir_value(loc=loc,ip=ip)],'','=f,0'if F==cutlass.Float32 else'=r,0',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _fS(ptr,*,loc=None,ip=None):
 return cutlass.Uint32(qkv_gate_m128_llvm.inline_asm(cutlass.Uint32.mlir_type,[ptr.toint(loc=loc,ip=ip).ir_value(loc=loc,ip=ip)],'ld.shared.b32 $0, [$1];','=r,r',has_side_effects=True,loc=loc,ip=ip))
class _k4:
 def __init__(self,m,n,k,bn,cs,kc,cwg,sp,codec):
  self.m,self.n,self.k=(m,n,k)
  self.bn,self.cs,self.kc,self.cwg,self.sp=(bn,cs,kc,cwg,sp)
  self.codec=codec
  self.cb=kc*8192
  self.xb=kc*bn*128
  self.slot=self.cb+self.xb
  self.ring=cs*self.slot
  self.outbytes=(bn*144+1023)//1024*1024
  self.redbytes=(cwg-1)*128*(bn//2)*4
  self.own=(4+sp-1)//sp
  self.recvbytes=(sp-1)*self.own*16*bn*4
  self.work=max(self.ring,self.outbytes+self.redbytes)
  self.bars=self.work+self.recvbytes
  self.sizes=self.bars+(2*cs+1)*8
  self.soff=self.sizes+(cs*kc*4+7)//8*8
  self.smem=self.soff+((k//64+1)*4+7)//8*8
 @cute.jit
 def __call__(self,w:cute.Tensor,off:cute.Tensor,x:cute.Tensor,y:cute.Tensor,stream:cuda.CUstream):
  I=cute.tile_to_shape(sm90_utils.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR,cutlass.BFloat16,64),cutlass.BFloat16),(self.bn,64),(0,1))
  F,N=pooler_m128_cpasync.make_tiled_tma_atom(pooler_m128_cpasync.CopyBulkTensorTileG2SOp(),x,I,(self.bn,64))
  self.kernel(w,off,F,N,I,y).launch(use_pdl=True,grid=(self.n//64,1,self.sp),block=(128*self.cwg+32,1,1),cluster=(1,1,self.sp),smem=self.smem,min_blocks_per_mp=1,stream=stream)
 @cute.jit
 def decode(self,p,size,frag,t):
  l=t%32
  r0=t//32*16+l//4
  if size==8192:
   for j in cutlass.range_constexpr(4):
    v=_fT(p+t*64+16*j)
    for q in cutlass.range_constexpr(4):
     frag[4*j+q]=v[q]
  else:
   b=cute.make_tensor(p,cute.make_layout(8192))
   Z=b[r0].to(cutlass.Uint32)
   h1=b[r0+8].to(cutlass.Uint32)
   V=_fT(p+64+t*16)
   Y=_fT(p+64+2048+t*16)
   ns=_fT(p+4160+t*16)
   O=_j9(Z,h1,17408)
   ss=(V[0],V[1],V[2],V[3],Y[0],Y[1],Y[2],Y[3])
   for s in cutlass.range_constexpr(4):
    for F in cutlass.range_constexpr(2):
     sb=ss[2*s+F]
     Q=ns[s]>>4*F
     if cutlass.const_expr(self.codec==0):
      e=O-(Q&cutlass.Uint32(252645135))
      lo=cute.arch.lop3(e<<7,sb,cutlass.Uint32(2155905152),228)
      hi=cute.arch.lop3(sb,e>>1,cutlass.Uint32(2155905152),228)
     else:
      e=O-(Q&cutlass.Uint32(117901063))
      lo=sb
      hi=cute.arch.lop3(Q<<4,e,cutlass.Uint32(2155905152),228)
     frag[4*s+2*F]=_j9(lo,hi,20800)
     frag[4*s+2*F+1]=_j9(lo,hi,29538)
   if size!=6208:
    ax=cute.make_tensor(cute.recast_ptr(p,dtype=cutlass.Uint32),cute.make_layout(2048))
    if Z>=192:
     I=1552+(Z-192)*32+l%4
     for s in cutlass.range_constexpr(4):
      frag[4*s]=_fS(p+4*(I+8*s))
      frag[4*s+2]=_fS(p+4*(I+8*s+4))
    if h1>=192:
     I=1552+(h1-192)*32+l%4
     for s in cutlass.range_constexpr(4):
      frag[4*s+1]=_fS(p+4*(I+8*s))
      frag[4*s+3]=_fS(p+4*(I+8*s+4))
 @cute.jit
 def stage(self,i,ns,t,sm,sz,bars,frag,acc):
  s=i%self.cs
  for a in cutlass.range_constexpr(1):
   for q in cutlass.range_constexpr(self.bn//2):
    acc[q,a]=_fh(acc[q,a])
  cute.nvgpu.warpgroup.wait_group(0)
  for a in cutlass.range_constexpr(1):
   for q in cutlass.range_constexpr(self.bn//2):
    acc[q,a]=_fh(acc[q,a])
  if i>=self.cwg and t==0 and(i-self.cwg+self.cs<ns):
   cute.arch.mbarrier_arrive(bars.iterator+self.cs+(i-self.cwg)%self.cs)
  cute.arch.mbarrier_wait(bars.iterator+s,i//self.cs&1)
  p=sm.iterator+s*self.slot
  Z=cutlass.Int32(0)
  for j in cutlass.range_constexpr(self.kc):
   O=sz[s*self.kc+j]
   self.decode(p+Z,O,frag[None,j],t)
   Z+=O
  for j in cutlass.range_constexpr(self.kc):
   for q in cutlass.range_constexpr(16):
    frag[q,j]=_fh(frag[q,j])
  cute.nvgpu.warpgroup.fence()
  for j in cutlass.range_constexpr(self.kc):
   a=(p+self.cb+j*self.bn*128).toint().to(cutlass.Uint64)
   V=(a&262143)>>4|cutlass.Uint64(1)<<16|cutlass.Uint64(64)<<32|cutlass.Uint64(1)<<62
   for N in cutlass.range_constexpr(4):
    Y=0
    v=_xj(frag[4*N,j],frag[4*N+1,j],frag[4*N+2,j],frag[4*N+3,j],V+2*N,tuple((acc[q,Y]for q in range(self.bn//2))))
    for q in cutlass.range_constexpr(self.bn//2):
     acc[q,Y]=v[q]
  cute.nvgpu.warpgroup.commit_group()
  for a in cutlass.range_constexpr(1):
   for q in cutlass.range_constexpr(self.bn//2):
    acc[q,a]=_fh(acc[q,a])
 @cute.kernel
 def kernel(self,w:cute.Tensor,off:cute.Tensor,atom:cute.CopyAtom,tx:cute.Tensor,sl:cute.ComposedLayout,y:cute.Tensor):
  _H(True)
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  Q,_,_=cute.arch.thread_idx()
  rt,_,Z=cute.arch.block_idx()
  kt=self.k//64
  ax=kt//self.kc
  an=Z*ax//self.sp
  ns=(Z+1)*ax//self.sp-an
  sm=cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024),cute.make_layout(self.smem))
  F=cute.make_tensor(cute.recast_ptr(sm.iterator+self.bars,dtype=cutlass.Uint64),cute.make_layout(2*self.cs+1))
  sz=cute.make_tensor(cute.recast_ptr(sm.iterator+self.sizes,dtype=cutlass.Int32),cute.make_layout(self.cs*self.kc))
  O=cute.make_tensor(cute.recast_ptr(sm.iterator+self.soff,dtype=cutlass.Int32),cute.make_layout(kt+1))
  if Q==0:
   for s in cutlass.range_constexpr(self.cs):
    cute.arch.mbarrier_init(F.iterator+s,1)
    cute.arch.mbarrier_init(F.iterator+self.cs+s,1)
   if cutlass.const_expr(self.sp>1):
    aL=(4+self.sp-1-Z)//self.sp
    cute.arch.mbarrier_init(F.iterator+2*self.cs,1)
    cute.arch.mbarrier_arrive_and_expect_tx(F.iterator+2*self.cs,(self.sp-1)*aL*16*self.bn*4)
   cute.arch.mbarrier_init_fence()
  for e in range(Q,ns*self.kc+1,128*self.cwg+32):
   O[e]=off[rt*kt+an*self.kc+e]
  cute.arch.sync_threads()
  if cutlass.const_expr(self.sp>1):
   cute.arch.cluster_arrive_relaxed()
  if Q>=128*self.cwg:
   gx=cute.local_tile(tx,(self.bn,64),(0,None))
   for i in range(ns):
    s=i%self.cs
    if i>=self.cs:
     cute.arch.mbarrier_wait(F.iterator+self.cs+s,i//self.cs-1&1)
    p=sm.iterator+s*self.slot
    o0=O[i*self.kc]
    nb=O[i*self.kc+self.kc]-o0
    if Q==128*self.cwg:
     for j in cutlass.range_constexpr(self.kc):
      sz[s*self.kc+j]=O[i*self.kc+j+1]-O[i*self.kc+j]
     cute.arch.mbarrier_arrive_and_expect_tx(F.iterator+s,nb+self.xb)
     _x9(p,w.iterator+o0,F.iterator+s,nb)
    for j in cutlass.range_constexpr(self.kc):
     sx=cute.make_tensor(cute.recast_ptr(p+self.cb+j*self.bn*128,sl.inner,dtype=cutlass.BFloat16),sl.outer)
     ts,tg=pooler_m128_cpasync.tma_partition(atom,0,cute.make_layout(1),cute.group_modes(sx,0,2),cute.group_modes(gx,0,2))
     cute.copy(atom,tg[None,(an+i)*self.kc+j],ts,tma_bar_ptr=F.iterator+s)
  else:
   g=Q//128
   t=Q%128
   I=cute.make_rmem_tensor(cute.make_layout((self.bn//2,1),stride=(1,self.bn//2)),cutlass.Float32)
   I.fill(0.0)
   ah=cute.make_rmem_tensor(cute.make_layout((16,self.kc),stride=(1,16)),cutlass.Uint32)
   ah.fill(0)
   for i in range(g,ns,self.cwg):
    self.stage(i,ns,t,sm,sz,F,ah,I)
   cute.nvgpu.warpgroup.wait_group(0)
   for q in cutlass.range_constexpr(self.bn//2):
    I[q,0]=_fh(I[q,0])
   if cutlass.const_expr(self.cwg>1):
    _f6(2,128*self.cwg)
   az=cute.make_tensor(cute.recast_ptr(sm.iterator+self.outbytes,dtype=cutlass.Float32),cute.make_layout(max(1,self.redbytes//4)))
   if cutlass.const_expr(self.cwg>1):
    if g>0:
     for q in cutlass.range_constexpr(self.bn//2):
      az[((g-1)*(self.bn//2)+q)*128+t]=I[q,0]
    _f6(2,128*self.cwg)
   if g==0:
    for p in cutlass.range_constexpr(self.cwg-1):
     for q in cutlass.range_constexpr(self.bn//2):
      I[q,0]+=az[(p*(self.bn//2)+q)*128+t]
    Y=t//32
    V=t%32
    N=Y%self.sp
    if cutlass.const_expr(self.sp>1):
     cute.arch.cluster_wait()
     am=cute.make_tensor(cute.recast_ptr(sm.iterator+self.work,dtype=cutlass.Float32),cute.make_layout(self.recvbytes//4))
     if N!=Z:
      aC=(Z-(Z>N).to(cutlass.Int32))*self.own+Y//self.sp
      for j4 in cutlass.range_constexpr(self.bn//8):
       ak=aC*16*self.bn+V*4+j4*128
       aD=tuple((_xi(I[4*j4+r,0])for r in range(4)))
       cute.arch.store_async_dsmem(am.iterator+cute.assume(ak,divby=4),aD,F.iterator+2*self.cs,N)
     _i6(F.iterator+2*self.cs,0)
     if N==Z:
      for p in cutlass.range_constexpr(self.sp-1):
       for j4 in cutlass.range_constexpr(self.bn//8):
        ak=(p*self.own+Y//self.sp)*16*self.bn+V*4+j4*128
        for r in cutlass.range_constexpr(4):
         I[4*j4+r,0]+=am[ak+r]
    ay=cute.make_tensor(cute.recast_ptr(sm.iterator,dtype=cutlass.BFloat16),cute.make_layout(self.outbytes//2))
    for j in cutlass.range_constexpr(self.bn//8):
     for q in cutlass.range_constexpr(4):
      ag=8*j+2*(V%4)+q%2
      aG=16*Y+V//4+8*(q//2)
      ay[ag*72+aG]=I[4*j+q,0].to(cutlass.BFloat16)
    _f6(1,128)
    for e in range(t,self.bn*8,128):
     ag=e//8
     ch=e%8
     if ag<self.m and(self.sp==1 or ch//2%self.sp==Z):
      aN=cute.make_tensor(ay.iterator+ag*72+ch*8,cute.make_layout(8))
      aH=cute.make_tensor(y.iterator+ag*self.n+rt*64+ch*8,cute.make_layout(8))
      _ju(aN.iterator,aH.iterator)
def _i5(device):
 t=torch.arange(128,device=device)[:,None]
 j=torch.arange(32,device=device)[None,:]
 w,l=(t//32,t%32)
 s,a,p=(j//8,j//2%4,j%2)
 return(16*w+l//4+8*(a&1))*64+16*s+2*(l%4)+p+8*(a>>1)
def _tD(w:torch.Tensor):
 n,k=w.shape
 N=n//64*(k//64)
 O=w.device
 u=(w.contiguous().view(torch.int16).to(torch.int32)&65535).view(n//64,64,k//64,64).permute(0,2,1,3)
 u=u.reshape(N,64,64)
 e=u>>8&127
 Q=e.amax(-1)
 F=Q-e.amin(-1)>7
 Y=F.sum(-1)
 I=Y>=16
 ag=torch.where(I,8192,6208+128*Y).to(torch.int64)
 Z=torch.zeros(N+1,dtype=torch.int64,device=O)
 Z[1:]=torch.cumsum(ag,0)
 ae=torch.cumsum(F.to(torch.int32),-1)-F.to(torch.int32)
 ap=torch.where(F,192+ae,Q)
 V=(~F)[:,:,None]
 fi=_i5(O).reshape(-1)
 sm=torch.where(V,u&255,0).view(N,4096)[:,fi]
 d=torch.where(V,Q[:,:,None]-e|u>>15<<3,0).view(N,4096)[:,fi].view(N,512,8)
 au=d[...,:4]|d[...,4:]<<4
 t=torch.zeros((N,8192),dtype=torch.uint8,device=O)
 t[:,:64]=ap.to(torch.uint8)
 t[:,64:4160]=sm.view(N,128,2,16).permute(0,2,1,3).reshape(N,4096).to(torch.uint8)
 t[:,4160:6208]=au.to(torch.uint8).view(N,2048)
 aq=u.to(torch.int16).contiguous().view(torch.uint8).view(N,64,128)
 ah=F&~I[:,None]
 if bool(ah.any()):
  b,r=ah.nonzero(as_tuple=True)
  aj=(b*8192+6208+128*ae[b,r].to(torch.int64))[:,None]+torch.arange(128,device=O)[None,:]
  t.view(-1)[aj.reshape(-1)]=aq[b,r].reshape(-1)
 if bool(I.any()):
  t[I]=u[I].view(-1,4096)[:,fi].to(torch.int16).contiguous().view(torch.uint8).view(-1,8192)
 al=torch.arange(8192,device=O)[None,:]<ag[:,None]
 assert int(Z[-1])<2**31,'bkp: int32 box offsets overflow'
 return(t[al].contiguous(),Z.to(torch.int32).contiguous())
_jk=57058928
def _wZ(weight,m=None,n=None,k=None):
 m=128 if m is None else int(m)
 n=4096 if n is None else int(n)
 k=8192 if k is None else int(k)
 if(m,n,k)!=(128,4096,8192):
  return None
 if weight.dtype!=torch.bfloat16 or not weight.is_cuda or tuple(weight.shape)!=(n,k):
  raise ValueError('BKP2 requires the BF16 pooler matrix')
 packed,I=_tD(weight)
 if packed.numel()>0.85*weight.numel()*2:
  return None
 packed=torch.cat([packed,packed.new_zeros(_jk-packed.numel())])
 F=cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
 cw=from_dlpack(packed,assumed_align=16)
 co=from_dlpack(I,assumed_align=4)
 x=torch.zeros((m,k),device=weight.device,dtype=torch.bfloat16)
 y=torch.empty((m*n,),device=weight.device,dtype=torch.bfloat16)
 N=_k4(m,n,k,128,4,2,2,2,1)
 fn=cute.compile(N,cw,co,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),F)
 fn(cw,co,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),F)
 def runner(x):
  if tuple(x.shape)!=(m,k)or x.dtype!=torch.bfloat16 or x.device!=packed.device:
   raise ValueError('input does not match prepared projection')
  y=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
  fn(cw,co,from_dlpack(x.contiguous(),assumed_align=16),from_dlpack(y.view(-1),assumed_align=16),cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner._tuning_resources={'compressed_bytes':packed.numel(),'raw_bytes':weight.numel()*2,'smem':N.smem}
 return runner
@qkv_gate_m128_dsl_user_op
def _dd(ptr,stream=False,*,loc=None,ip=None):
 I='ld.global.L1::no_allocate.L2::256B.v4.u32'if stream else'ld.global.nc.v4.u32'
 F=qkv_gate_m128_llvm.inline_asm(o_m008_ir.Type.parse('!llvm.struct<(i32, i32, i32, i32)>'),[ptr.toint(loc=loc,ip=ip).ir_value(loc=loc,ip=ip)],I+' {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return tuple((cutlass.Uint32(qkv_gate_m128_llvm.extractvalue(cutlass.Uint32.mlir_type,F,[i],loc=loc,ip=ip))for i in range(4)))
class _o8:
 def __init__(self,m,n,k,warps,unroll):
  self.m,self.n,self.k=(m,n,k)
  self.warps,self.unroll=(warps,unroll)
  self.tokens=(m+7)//8
 @cute.jit
 def __call__(self,w:cute.Tensor,x:cute.Tensor,y:cute.Tensor,stream:cuda.CUstream):
  self.kernel(w,x,y).launch(use_pdl=True,grid=(self.n//16,1,1),block=(self.warps*32,1,1),min_blocks_per_mp=1,max_number_threads=(self.warps*32,1,1),preferred_smem_carveout=25,stream=stream)
 @cute.jit
 def load(self,w,x,tile,lane,warp,step,af,bf,first=False):
  for u in cutlass.range_constexpr(self.unroll):
   s=warp*(self.k//32//self.warps)+step+u
   O=w.iterator+tile*(self.k//32)*512+s*512+lane*8
   V=_dd(O,True)
   Q=_dd(O+256,True)
   for r in cutlass.range_constexpr(4):
    af[u,r]=V[r]
    af[u,r+4]=Q[r]
  if cutlass.const_expr(first):
   cute.arch.griddepcontrol_wait()
   cute.arch.griddepcontrol_launch_dependents()
  for u in cutlass.range_constexpr(self.unroll):
   s=warp*(self.k//32//self.warps)+step+u
   for j in cutlass.range_constexpr(self.tokens):
    F=j*8+lane//4
    v=(cutlass.Uint32(0),cutlass.Uint32(0),cutlass.Uint32(0),cutlass.Uint32(0))
    if F<self.m:
     v=_dd(x.iterator+F*self.k+s*32+8*(lane%4))
    for r in cutlass.range_constexpr(4):
     bf[u,j,r]=v[r]
 @cute.jit
 def compute(self,af,bf,acc):
  for u in cutlass.range_constexpr(self.unroll):
   for j in cutlass.range_constexpr(self.tokens):
    v=_p2(af[u,0],af[u,4],af[u,1],af[u,5],bf[u,j,0],bf[u,j,1],acc[j,0],acc[j,1],acc[j,2],acc[j,3])
    v=_p2(af[u,2],af[u,6],af[u,3],af[u,7],bf[u,j,2],bf[u,j,3],v[0],v[1],v[2],v[3])
    for r in cutlass.range_constexpr(4):
     acc[j,r]=v[r]
 @cute.kernel
 def kernel(self,w:cute.Tensor,x:cute.Tensor,y:cute.Tensor):
  _H()
  ag,_,_=cute.arch.thread_idx()
  V,_,_=cute.arch.block_idx()
  F=ag%32
  O=ag//32
  Y=cute.make_rmem_tensor(cute.make_layout((self.tokens,4),stride=(4,1)),cutlass.Float32)
  Y.fill(0.0)
  a0=cute.make_rmem_tensor(cute.make_layout((self.unroll,8),stride=(8,1)),cutlass.Uint32)
  a1=cute.make_rmem_tensor_like(a0)
  b0=cute.make_rmem_tensor(cute.make_layout((self.unroll,self.tokens,4),stride=(self.tokens*4,4,1)),cutlass.Uint32)
  b1=cute.make_rmem_tensor_like(b0)
  if cutlass.const_expr(self.m==8 and self.k//32//self.warps==2*self.unroll):
   cute.arch.griddepcontrol_launch_dependents()
   for ah in cutlass.range_constexpr(2):
    an=a0 if ah==0 else a1
    for ae in cutlass.range_constexpr(self.unroll):
     ap=O*(self.k//32//self.warps)+ah*self.unroll+ae
     aq=w.iterator+V*(self.k//32)*512+ap*512+F*8
     aG=_dd(aq,True)
     aF=_dd(aq+256,True)
     for Z in cutlass.range_constexpr(4):
      an[ae,Z]=aG[Z]
      an[ae,Z+4]=aF[Z]
   cute.arch.griddepcontrol_wait()
   for ah in cutlass.range_constexpr(2):
    aE=b0 if ah==0 else b1
    for ae in cutlass.range_constexpr(self.unroll):
     ap=O*(self.k//32//self.warps)+ah*self.unroll+ae
     for aA in cutlass.range_constexpr(self.tokens):
      aj=aA*8+F//4
      aB=(cutlass.Uint32(0),cutlass.Uint32(0),cutlass.Uint32(0),cutlass.Uint32(0))
      if aj<self.m:
       aB=_dd(x.iterator+aj*self.k+ap*32+8*(F%4),True)
      for Z in cutlass.range_constexpr(4):
       aE[ae,aA,Z]=aB[Z]
   self.compute(a0,b0,Y)
   self.compute(a1,b1,Y)
  else:
   self.load(w,x,V,F,O,0,a0,b0,True)
   for s in range(0,self.k//32//self.warps,2*self.unroll):
    self.load(w,x,V,F,O,s+self.unroll,a1,b1)
    self.compute(a0,b0,Y)
    if s+2*self.unroll<self.k//32//self.warps:
     self.load(w,x,V,F,O,s+2*self.unroll,a0,b0)
    self.compute(a1,b1,Y)
  au=utils.SmemAllocator()
  if cutlass.const_expr(self.m==1):
   Q=au.allocate_tensor(cutlass.Float32,cute.make_layout((16,self.warps+1),stride=(self.warps+1,1)))
   if F%4==0:
    Q[F//4,O]=Y[0,0]
    Q[F//4+8,O]=Y[0,2]
   cute.arch.sync_threads()
   for aC in range(O,16,self.warps):
    v=cutlass.Float32(0.0)
    if F<self.warps:
     v=Q[aC,F]
    for d in cutlass.range_constexpr(5):
     v+=cute.arch.shuffle_sync_down(v,16>>d)
    if F==0:
     y[V*16+aC]=v.to(cutlass.BFloat16)
  else:
   I=self.tokens*128
   N=min(max(self.warps*32//I,1),self.warps)
   Q=au.allocate_tensor(cutlass.Float32,cute.make_layout((self.warps+N,I),stride=(I,1)))
   for j in cutlass.range_constexpr(self.tokens):
    for r in cutlass.range_constexpr(4):
     Q[O,(j*4+r)*32+F]=Y[j,r]
   cute.arch.sync_threads()
   if cutlass.const_expr(N>1):
    if ag<N*I:
     e=ag%I
     ak=ag//I
     v=cutlass.Float32(0.0)
     for p in cutlass.range_constexpr(self.warps//N):
      v+=Q[ak*(self.warps//N)+p,e]
     Q[self.warps+ak,e]=v
    cute.arch.sync_threads()
   for e in range(ag,I,self.warps*32):
    ln=e%32
    r=e//32%4
    j=e//128
    aD=j*8+2*(ln%4)+r%2
    if aD<self.m:
     v=cutlass.Float32(0.0)
     if cutlass.const_expr(N>1):
      for p in cutlass.range_constexpr(N):
       v+=Q[self.warps+p,e]
     else:
      for p in cutlass.range_constexpr(self.warps):
       v+=Q[p,e]
     y[aD*self.n+V*16+ln//4+8*(r//2)]=v.to(cutlass.BFloat16)
_gk="--opt-level 2 --ptxas-options '--register-usage-level=10'"
def _vk(weight,m=None,n=None,k=None):
 m=8 if m is None else int(m)
 n=(1024 if m<=8 else int(weight.shape[0]))if n is None else int(n)
 k=int(weight.shape[1])if k is None else int(k)
 if weight.dtype!=torch.bfloat16 or not weight.is_cuda or m<1 or n%16 or k%32 or(n>weight.shape[0])or(k>weight.shape[1]):
  raise ValueError('invalid aligned BF16 projection shape')
 if m>32 or k%256:
  return None
 I=32 if m==1 else 32
 F=2 if m==1 else 2
 if k//32//I%(2*F)or k<32*I:
  I=4
  F=1
 if k//32//I%(2*F):
  return None
 w=weight[:n,:k].contiguous().view(n//16,2,8,k//32,4,8).permute(0,3,1,2,4,5).contiguous().view(-1)
 wc=from_dlpack(w,assumed_align=16)
 x=torch.empty((m*k,),device=w.device,dtype=torch.bfloat16)
 y=torch.empty((m*n,),device=w.device,dtype=torch.bfloat16)
 N=_o8(m,n,k,I,F)
 fn=cute.compile(N,wc,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),make_fake_stream(),options=_gk)
 def runner(x):
  if tuple(x.shape)!=(m,k)or x.dtype!=torch.bfloat16 or x.device!=w.device:
   raise ValueError('activation shape/dtype/device mismatch')
  F=x.contiguous()
  y=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
  fn(wc,from_dlpack(F.view(-1),assumed_align=16),from_dlpack(y.view(-1),assumed_align=16),cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 return runner
class _it:
 def __init__(self,acc_dtype:type[cutlass.Numeric],tile_shape_mn:tuple[int,int],cluster_shape_mn:tuple[int,int],swizzle_size:int,raster_along_m:bool):
  self.acc_dtype=acc_dtype
  self.cluster_shape_mn=cluster_shape_mn
  self.swizzle_size=swizzle_size
  self.raster_along_m=raster_along_m
  self.mma_inst_shape_mn=None
  self.tile_shape_mnk=(*tile_shape_mn,1)
  self.atom_layout_mnk=(2,1,1)
  self.num_mcast_ctas_a=None
  self.num_mcast_ctas_b=None
  self.is_a_mcast=False
  self.is_b_mcast=False
  self.tiled_mma=None
  self.occupancy=1
  self.num_dma_warp_groups=1
  self.num_mma_warp_groups=math.prod(self.atom_layout_mnk)
  self.num_warps_per_warp_group=4
  self.num_threads_per_warp_group=self.num_warps_per_warp_group*32
  self.threads_per_cta=(self.num_dma_warp_groups+self.num_mma_warp_groups)*self.num_threads_per_warp_group
  self.load_warp_id=0
  self.epi_store_warp_id=self.num_dma_warp_groups*self.num_warps_per_warp_group
  self.load_register_requirement=40
  self.mma_register_requirement=232
  self.smem_capacity=utils.get_smem_capacity_in_bytes('sm_90')
  self.ab_stage=None
  self.epi_stage=None
  self.a_smem_layout_staged=None
  self.b_smem_layout_staged=None
  self.epi_smem_layout_staged=None
  self.epi_tile=None
  self.shared_storage=None
  self.buffer_align_bytes=1024
  self.num_mma_threads=self.num_mma_warp_groups*self.num_threads_per_warp_group
  self.epilog_sync_barrier=pipeline.NamedBarrier(barrier_id=1,num_threads=self.num_mma_threads)
 def _setup_attributes(self):
  if self.tile_shape_mnk[0]not in[64,128]:
   raise ValueError('CTA tile shape M must be 64/128')
  if self.tile_shape_mnk[1]not in[64,128,256]:
   raise ValueError('CTA tile shape N must be 64/128/256')
  self.tiled_mma=sm90_utils.make_trivial_tiled_mma(self.a_dtype,self.b_dtype,self.a_layout.sm90_mma_major_mode(),self.b_layout.sm90_mma_major_mode(),self.acc_dtype,self.atom_layout_mnk,tiler_mn=(64,self.tile_shape_mnk[1]))
  F=cute.size(self.tiled_mma.shape_mnk,mode=[2])
  I=4
  self.tile_shape_mnk=(self.tile_shape_mnk[0],self.tile_shape_mnk[1],F*I)
  self.cta_layout_mnk=cute.make_layout((*self.cluster_shape_mn,1))
  self.num_mcast_ctas_a=self.cluster_shape_mn[1]
  self.num_mcast_ctas_b=self.cluster_shape_mn[0]
  self.is_a_mcast=self.num_mcast_ctas_a>1
  self.is_b_mcast=self.num_mcast_ctas_b>1
  N=self.atom_layout_mnk==(2,1,1)
  self.epi_tile=self._sm90_compute_tile_shape_or_override(self.tile_shape_mnk,self.c_dtype,is_cooperative=N)
  self.ab_stage,self.epi_stage=self._compute_stages(self.tile_shape_mnk,self.a_dtype,self.b_dtype,self.epi_tile,self.c_dtype,self.smem_capacity,self.occupancy)
  self.a_smem_layout_staged,self.b_smem_layout_staged,self.epi_smem_layout_staged=self._make_smem_layouts(self.tile_shape_mnk,self.epi_tile,self.a_dtype,self.a_layout,self.b_dtype,self.b_layout,self.ab_stage,self.c_dtype,self.c_layout,self.epi_stage)
  self.ab_bytes=cute.size_in_bytes(self.a_dtype,self.a_smem_layout_staged)+cute.size_in_bytes(self.b_dtype,self.b_smem_layout_staged)
  self.epi_bytes=cute.size_in_bytes(self.c_dtype,self.epi_smem_layout_staged)
  if self.ab_stage<=1 or self.ab_bytes+self.epi_bytes+1024>self.smem_capacity:
   raise ValueError('unsafe persistent shared-memory/pipeline configuration')
 @cute.jit
 def __call__(self,a:cute.Tensor,b:cute.Tensor,c:cute.Tensor,max_active_clusters:cutlass.Constexpr,stream:cuda.CUstream):
  self.a_dtype=a.element_type
  self.b_dtype=b.element_type
  self.c_dtype=c.element_type
  self.a_layout=utils.LayoutEnum.from_tensor(a)
  self.b_layout=utils.LayoutEnum.from_tensor(b)
  self.c_layout=utils.LayoutEnum.from_tensor(c)
  if cutlass.const_expr(self.a_dtype.width==16 and self.a_dtype!=self.b_dtype):
   raise TypeError(f'Type mismatch: {self.a_dtype} != {self.b_dtype}')
  if cutlass.const_expr(self.a_dtype.width!=self.b_dtype.width):
   raise TypeError(f'Type width mismatch: {self.a_dtype.width} != {self.b_dtype.width}')
  if cutlass.const_expr(self.a_dtype.width!=16 and self.a_dtype.width!=8):
   raise TypeError('a_dtype should be float16, float8, or int8 ')
  self._setup_attributes()
  Q,I=self._make_tma_atoms_and_tensors(a,self.a_smem_layout_staged,(self.tile_shape_mnk[0],self.tile_shape_mnk[2]),self.cluster_shape_mn[1])
  V,N=self._make_tma_atoms_and_tensors(b,self.b_smem_layout_staged,(self.tile_shape_mnk[1],self.tile_shape_mnk[2]),self.cluster_shape_mn[0])
  Y,O=self._make_tma_store_atoms_and_tensors(c,self.epi_smem_layout_staged,self.epi_tile)
  F,Z=self._compute_grid(c,self.tile_shape_mnk,self.cluster_shape_mn,self.swizzle_size,self.raster_along_m,max_active_clusters)
  @cute.struct
  class SharedStorage:
   mainloop_pipeline_array_ptr:cute.struct.MemRange[cutlass.Int64,self.ab_stage*2]
   sA:cute.struct.Align[cute.struct.MemRange[self.a_dtype,cute.cosize(self.a_smem_layout_staged)],self.buffer_align_bytes]
   sB:cute.struct.Align[cute.struct.MemRange[self.b_dtype,cute.cosize(self.b_smem_layout_staged)],self.buffer_align_bytes]
   sC:cute.struct.Align[cute.struct.MemRange[self.c_dtype,cute.cosize(self.epi_smem_layout_staged)],self.buffer_align_bytes]
  self.shared_storage=SharedStorage
  self.kernel(Q,I,V,N,Y,O,self.tiled_mma,self.cta_layout_mnk,self.a_smem_layout_staged,self.b_smem_layout_staged,self.epi_smem_layout_staged,F).launch(use_pdl=True,grid=Z,block=[self.threads_per_cta,1,1],cluster=(*self.cluster_shape_mn,1),min_blocks_per_mp=1,stream=stream)
  return
 @cute.kernel
 def kernel(self,tma_atom_a:cute.CopyAtom,mA_mkl:cute.Tensor,tma_atom_b:cute.CopyAtom,mB_nkl:cute.Tensor,tma_atom_c:cute.CopyAtom,mC_mnl:cute.Tensor,tiled_mma:cute.TiledMma,cta_layout_mnk:cute.Layout,a_smem_layout_staged:cute.ComposedLayout,b_smem_layout_staged:cute.ComposedLayout,epi_smem_layout_staged:cute.ComposedLayout,tile_sched_params:utils.PersistentTileSchedulerParams):
  _H()
  cute.arch.griddepcontrol_launch_dependents()
  bT,_,_=cute.arch.thread_idx()
  aB=cute.arch.warp_idx()
  aB=cute.arch.make_warp_uniform(aB)
  if aB==0:
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
   cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_c)
  aH=cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
  ae=cta_layout_mnk.get_flat_coord(aH)
  az=cute.make_layout_image_mask(cta_layout_mnk,ae,mode=1)
  an=cute.make_layout_image_mask(cta_layout_mnk,ae,mode=0)
  az=az if self.is_a_mcast else 0
  an=an if self.is_b_mcast else 0
  aX=cute.slice_(a_smem_layout_staged,(None,None,0))
  aY=cute.slice_(b_smem_layout_staged,(None,None,0))
  aW=cute.size_in_bytes(self.a_dtype,aX)+cute.size_in_bytes(self.b_dtype,aY)
  bX=cutlass.utils.SmemAllocator()
  aM=bX.allocate(self.shared_storage)
  au=aM.mainloop_pipeline_array_ptr.data_ptr()
  al=pipeline.CooperativeGroup(pipeline.Agent.Thread)
  ba=self.num_mcast_ctas_a+self.num_mcast_ctas_b-1
  aG=ba*self.num_mma_warp_groups*self.num_warps_per_warp_group
  ak=pipeline.CooperativeGroup(pipeline.Agent.Thread,aG)
  N=pipeline.PipelineTmaAsync.create(barrier_storage=au,num_stages=self.ab_stage,producer_group=al,consumer_group=ak,tx_count=aW,cta_layout_vmnk=cute.make_layout((1,*cta_layout_mnk.shape)),defer_sync=True)
  pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn,is_relaxed=True)
  sA=aM.sA.get_tensor(a_smem_layout_staged.outer,swizzle=a_smem_layout_staged.inner)
  sB=aM.sB.get_tensor(b_smem_layout_staged.outer,swizzle=b_smem_layout_staged.inner)
  sC=aM.sC.get_tensor(epi_smem_layout_staged.outer,swizzle=epi_smem_layout_staged.inner)
  bo=cute.local_tile(mA_mkl,cute.slice_(self.tile_shape_mnk,(None,0,None)),(None,None,None))
  bM=cute.local_tile(mB_nkl,cute.slice_(self.tile_shape_mnk,(0,None,None)),(None,None,None))
  br=cute.local_tile(mC_mnl,cute.slice_(self.tile_shape_mnk,(None,None,0)),(None,None,None))
  a4=cute.make_layout(cute.slice_(cta_layout_mnk,(0,None,0)).shape)
  bd=ae[1]
  bZ,bY=cute.nvgpu.cpasync.tma_partition(tma_atom_a,bd,a4,cute.group_modes(sA,0,2),cute.group_modes(bo,0,2))
  a5=cute.make_layout(cute.slice_(cta_layout_mnk,(None,0,0)).shape)
  bi=ae[0]
  bR,bP=cute.nvgpu.cpasync.tma_partition(tma_atom_b,bi,a5,cute.group_modes(sB,0,2),cute.group_modes(bM,0,2))
  aE=cute.arch.make_warp_uniform(bT//self.num_threads_per_warp_group)
  ap=cute.make_layout(self.num_mma_warp_groups,stride=self.num_threads_per_warp_group)
  aV=tiled_mma.get_slice(ap(aE-self.num_dma_warp_groups))
  b5=aV.partition_A(sA)
  b6=aV.partition_B(sB)
  bF=tiled_mma.make_fragment_A(b5)
  bS=tiled_mma.make_fragment_B(b6)
  b3=aV.partition_C(br)
  bh=b3.shape[:3]
  ag=cute.make_rmem_tensor(bh,self.acc_dtype)
  ay=cute.size(bo,mode=[3])
  pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
  ax=aE<self.num_dma_warp_groups
  if ax:
   cute.arch.setmaxregister_decrease(self.load_register_requirement)
  if aB==self.load_warp_id:
   V=utils.StaticPersistentTileScheduler.create(tile_sched_params,cute.arch.block_idx(),cute.arch.grid_dim())
   Y=V.initial_work_tile_info()
   F=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer,self.ab_stage)
   bN=cutlass.min(ay,self.ab_stage)
   if Y.is_valid_tile:
    bV=Y.tile_idx
    bE=bP[None,bV[1],None,bV[2]]
    aw=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer,self.ab_stage)
    for b9 in range(bN):
     N.producer_acquire(aw)
     cute.copy(tma_atom_b,bE[None,aw.count],bR[None,aw.index],tma_bar_ptr=N.producer_get_barrier(aw),mcast_mask=an)
     aw.advance()
   cute.arch.griddepcontrol_wait()
   bI=cutlass.Int32(1)
   while Y.is_valid_tile:
    Q=Y.tile_idx
    bC=bY[None,Q[0],None,Q[2]]
    bD=bP[None,Q[1],None,Q[2]]
    F.reset_count()
    for aS in range(ay):
     bU=cutlass.Int32(bI!=0)&cutlass.Int32(aS<bN)
     if bU==0:
      N.producer_acquire(F)
     bO=bC[None,F.count]
     bu=bZ[None,F.index]
     bQ=bD[None,F.count]
     bz=bR[None,F.index]
     cute.copy(tma_atom_a,bO,bu,tma_bar_ptr=N.producer_get_barrier(F),mcast_mask=az)
     if bU==0:
      cute.copy(tma_atom_b,bQ,bz,tma_bar_ptr=N.producer_get_barrier(F),mcast_mask=an)
     N.producer_commit(F)
     F.advance()
    bI=cutlass.Int32(0)
    V.advance_to_next_work()
    Y=V.get_current_work()
   N.producer_tail(F)
  if not ax:
   cute.arch.setmaxregister_increase(self.mma_register_requirement)
   V=utils.StaticPersistentTileScheduler.create(tile_sched_params,cute.arch.block_idx(),cute.arch.grid_dim())
   Y=V.initial_work_tile_info()
   I=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer,self.ab_stage)
   O=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer,self.ab_stage)
   aJ=cute.size(bF,mode=[2])
   aZ=sm90_utils.sm90_get_smem_store_op(self.c_layout,elem_ty_d=self.c_dtype,elem_ty_acc=self.acc_dtype)
   a8=cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(),4),self.c_dtype)
   aN=cute.make_tiled_copy_C_atom(a8,tiled_mma)
   aq=cute.make_tiled_copy_S(aZ,aN)
   aL=aq.get_slice(bT-self.num_dma_warp_groups*self.num_threads_per_warp_group)
   bA=aL.partition_D(sC)
   bG=aq.retile(ag)
   bB=cute.shape(aL.partition_S(sC))
   aF=cute.make_layout(bB[:3])
   a7=cute.make_rmem_tensor(aF.shape,self.acc_dtype)
   aT=cute.make_rmem_tensor(aF.shape,self.c_dtype)
   aP=cute.size(a7)
   aO=1
   am=min(aO,ay)
   aA=pipeline.CooperativeGroup(pipeline.Agent.Thread,self.num_mma_threads)
   aj=pipeline.PipelineTmaStore.create(num_stages=self.epi_stage,producer_group=aA)
   while Y.is_valid_tile:
    Q=Y.tile_idx
    a6=br[None,None,*Q]
    I.reset_count()
    O.reset_count()
    ag.fill(0.0)
    tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE,True)
    cute.nvgpu.warpgroup.fence()
    for aS in range(am):
     N.consumer_wait(I)
     for aC in cutlass.range_constexpr(aJ):
      ah=(None,None,aC,I.index)
      cute.gemm(tiled_mma,ag,bF[ah],bS[ah],ag)
     cute.nvgpu.warpgroup.commit_group()
     I.advance()
    for aS in range(am,ay):
     N.consumer_wait(I)
     for aC in cutlass.range_constexpr(aJ):
      ah=(None,None,aC,I.index)
      cute.gemm(tiled_mma,ag,bF[ah],bS[ah],ag)
     cute.nvgpu.warpgroup.commit_group()
     cute.nvgpu.warpgroup.wait_group(aO)
     N.consumer_release(O)
     O.advance()
     I.advance()
    cute.nvgpu.warpgroup.wait_group(0)
    for aS in range(am):
     N.consumer_release(O)
     O.advance()
    Z=cute.zipped_divide(a6,self.epi_tile)
    bL,bK=cute.nvgpu.cpasync.tma_partition(tma_atom_c,0,cute.make_layout(1),cute.group_modes(sC,0,2),Z)
    aI=cute.size(Z,mode=[1])
    aD=Z.shape[1]
    aR=cute.make_layout(aD,stride=(aD[1],1))
    aK=V.num_tiles_executed*aI
    for aU in cutlass.range_constexpr(aI):
     for bH in cutlass.range_constexpr(aP):
      a7[bH]=bG[aU*aP+bH]
     bJ=a7.load()
     aT.store(bJ.to(self.c_dtype))
     aQ=(aK+aU)%cute.size(bA,mode=[3])
     cute.copy(aq,aT,bA[None,None,None,aQ])
     cute.arch.fence_proxy('async.shared',space='cta')
     self.epilog_sync_barrier.arrive_and_wait()
     a9=aR.get_hier_coord(aU)
     if aB==self.epi_store_warp_id:
      cute.copy(tma_atom_c,bL[None,aQ],bK[None,a9])
      aj.producer_commit()
      aj.producer_acquire()
     self.epilog_sync_barrier.arrive_and_wait()
    V.advance_to_next_work()
    Y=V.get_current_work()
   aj.producer_tail()
 @staticmethod
 def _compute_stages(tile_shape_mnk:tuple[int,int,int],a_dtype:type[cutlass.Numeric],b_dtype:type[cutlass.Numeric],epi_tile:tuple[int,int],c_dtype:type[cutlass.Numeric],smem_capacity:int,occupancy:int)->tuple[int,int]:
  Y=cute.slice_(tile_shape_mnk,(None,0,None))
  Z=cute.slice_(tile_shape_mnk,(0,None,None))
  F=cute.size(Y)*a_dtype.width//8+cute.size(Z)*b_dtype.width//8
  N=cute.size(epi_tile)*c_dtype.width//8
  O=4
  Q=N*O
  I=1024
  V=(smem_capacity//occupancy-(I+Q))//F
  return(min(V,6),O)
 @staticmethod
 def _sm90_compute_tile_shape_or_override(tile_shape_mnk:tuple[int,int,int],element_type:type[cutlass.Numeric],is_cooperative:bool=False,epi_tile_override:Optional[tuple[int,int]]=None)->tuple[int,int]:
  if epi_tile_override is not None:
   return epi_tile_override
  if is_cooperative:
   F=min(128,cute.size(tile_shape_mnk,mode=[0]))
   I=min(32,cute.size(tile_shape_mnk,mode=[1]))
   return(F,I)
  else:
   N=64 if element_type.width==8 else 32
   F=min(64,cute.size(tile_shape_mnk,mode=[0]))
   I=min(N,cute.size(tile_shape_mnk,mode=[1]))
   return(F,I)
 @staticmethod
 def _make_smem_layouts(tile_shape_mnk:tuple[int,int,int],epi_tile:tuple[int,int],a_dtype:type[cutlass.Numeric],a_layout:utils.LayoutEnum,b_dtype:type[cutlass.Numeric],b_layout:utils.LayoutEnum,ab_stage:int,c_dtype:type[cutlass.Numeric],c_layout:utils.LayoutEnum,epi_stage:int)->tuple[cute.ComposedLayout,cute.ComposedLayout,cute.ComposedLayout]:
  aj=cute.slice_(tile_shape_mnk,(None,0,None))
  O=a_layout.sm90_mma_major_mode()==cute.nvgpu.warpgroup.OperandMajorMode.K
  V=b_layout.sm90_mma_major_mode()==cute.nvgpu.warpgroup.OperandMajorMode.K
  ae=tile_shape_mnk[2 if O else 0]
  Q=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(a_layout,a_dtype,ae),a_dtype)
  I=cute.tile_to_shape(Q,cute.append(aj,ab_stage),order=(0,1,2)if O else(1,0,2))
  ak=cute.slice_(tile_shape_mnk,(0,None,None))
  ag=tile_shape_mnk[2 if V else 1]
  Y=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(b_layout,b_dtype,ag),b_dtype)
  N=cute.tile_to_shape(Y,cute.append(ak,ab_stage),order=(0,1,2)if V else(1,0,2))
  al=epi_tile
  ah=epi_tile[1]if c_layout.is_n_major_c()else epi_tile[0]
  Z=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(c_layout,c_dtype,ah),c_dtype)
  F=cute.tile_to_shape(Z,cute.append(al,epi_stage),order=(1,0,2)if c_layout.is_m_major_c()else(0,1,2))
  return(I,N,F)
 @staticmethod
 def _compute_grid(c:cute.Tensor,tile_shape_mnk:tuple[int,int,int],cluster_shape_mn:tuple[int,int],swizzle_size:int,raster_along_m:bool,max_active_clusters:cutlass.Constexpr)->tuple[int,int,int]:
  O=cute.slice_(tile_shape_mnk,(None,None,0))
  V=cute.zipped_divide(c,tiler=O)
  N=V[0,(None,None,None)].shape
  I=(*cluster_shape_mn,1)
  F=utils.PersistentTileSchedulerParams(N,I,swizzle_size,raster_along_m)
  Q=utils.StaticPersistentTileScheduler.get_grid_shape(F,max_active_clusters)
  return(F,Q)
 @staticmethod
 def _make_tma_store_atoms_and_tensors(tensor_c:cute.Tensor,epi_smem_layout_staged:cute.ComposedLayout,epi_tile:tuple[int,int])->tuple[cute.CopyAtom,cute.Tensor]:
  F=cute.slice_(epi_smem_layout_staged,(None,None,0))
  N,I=cute.nvgpu.cpasync.make_tiled_tma_atom(cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),tensor_c,F,epi_tile)
  return(N,I)
 @staticmethod
 def _make_tma_atoms_and_tensors(tensor:cute.Tensor,smem_layout_staged:cute.ComposedLayout,smem_tile:tuple[int,int],mcast_dim:int)->tuple[cute.CopyAtom,cute.Tensor]:
  O=cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()if mcast_dim==1 else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
  F=cute.slice_(smem_layout_staged,(None,None,0))
  N,I=cute.nvgpu.cpasync.make_tiled_tma_atom(O,tensor,F,smem_tile,num_multicast=mcast_dim)
  return(N,I)
 @staticmethod
 def is_valid_dtypes(a_dtype:Type[cutlass.Numeric],b_dtype:Type[cutlass.Numeric],acc_dtype:Type[cutlass.Numeric],c_dtype:Type[cutlass.Numeric],a_major:str,b_major:str)->bool:
  F=True
  I={cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2,cutlass.Uint8,cutlass.Int8}
  if a_dtype not in I:
   F=False
  if b_dtype not in I:
   F=False
  if a_dtype.width==16 and a_dtype!=b_dtype:
   F=False
  if a_dtype.width!=b_dtype.width:
   F=False
  if not a_dtype.is_same_kind(b_dtype):
   F=False
  if a_dtype.width==8 and a_major!='k'or(b_dtype.width==8 and b_major!='k'):
   F=False
  N={cutlass.Float32:{cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Float16:{cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Int32:{cutlass.Uint8,cutlass.Int8}}
  if a_dtype not in N[acc_dtype]:
   F=False
  O={cutlass.Float32:{cutlass.Float32,cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Float16:{cutlass.Float32,cutlass.Float16,cutlass.Float8E4M3FN,cutlass.Float8E5M2},cutlass.Int32:{cutlass.Float32,cutlass.Float16,cutlass.Int32,cutlass.Int8,cutlass.Uint8}}
  if c_dtype not in O[acc_dtype]:
   F=False
  return F
 @staticmethod
 def is_valid_tensor_alignment(m:int,n:int,k:int,l:int,ab_dtype:Type[cutlass.Numeric],c_dtype:Type[cutlass.Numeric],a_major:str,b_major:str,c_major:str)->bool:
  F=True
  def check_contigous_16B_alignment(dtype,is_mode0_major,tensor_shape):
   N=0 if is_mode0_major else 1
   I=tensor_shape[N]
   F=16*8//dtype.width
   return I%F==0
  if not check_contigous_16B_alignment(ab_dtype,a_major=='m',(m,k,l))or not check_contigous_16B_alignment(ab_dtype,b_major=='n',(n,k,l))or(not check_contigous_16B_alignment(c_dtype,c_major=='m',(m,n,l))):
   F=False
  return F
def _vn(weight,m=None,n=None,k=None):
 m=256 if m is None else int(m)
 n=(1024 if m<=8 else 8192)if n is None else int(n)
 k=4096 if k is None else int(k)
 if(m,n,k)!=(256,8192,4096):
  return None
 if weight.dtype!=torch.bfloat16 or not weight.is_cuda or weight.shape!=(n,k):
  raise ValueError('prepared weight must be the CUDA BF16 unpooler matrix')
 prepared_weight=weight.t().contiguous().t()if True else weight.contiguous()
 cute_weight=from_dlpack(prepared_weight.unsqueeze(0).permute(1,2,0),assumed_align=16)
 Q=torch.zeros((1,m,k),device=weight.device,dtype=torch.bfloat16).permute(1,2,0)
 gm,gn=(n,m)if False else(m,n)
 O=torch.empty((1,gm,gn),device=weight.device,dtype=torch.bfloat16).permute(1,2,0)
 cx,cc=(from_dlpack(Q,assumed_align=16),from_dlpack(O,assumed_align=16))
 a,b=(cute_weight,cx)if False else(cx,cute_weight)
 F=_it(cutlass.Float32,(128,128),(2,1),1,True)
 I=cutlass.utils.HardwareInfo().get_max_active_clusters(2)*1
 N=cuda.CUstream(torch.cuda.current_stream(weight.device).cuda_stream)
 compiled=cute.compile(F,a,b,cc,I,N)
 compiled(a,b,cc,N)
 def runner(x):
  if tuple(x.shape)!=(m,k)or x.dtype!=torch.bfloat16 or x.device!=prepared_weight.device:
   raise ValueError('input does not match this prepared projection')
  I=from_dlpack(x.contiguous().unsqueeze(0).permute(1,2,0),assumed_align=16)
  F=torch.empty((gm,gn),device=x.device,dtype=torch.bfloat16)
  N=from_dlpack(F.unsqueeze(0).permute(1,2,0),assumed_align=16)
  a,b=(cute_weight,I)if False else(I,cute_weight)
  compiled(a,b,N,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return F.t()if False else F
 runner._tuning_resources={'ab_stage':int(F.ab_stage),'ab_bytes':int(F.ab_bytes),'epi_bytes':int(F.epi_bytes),'threads':F.threads_per_cta,'max_active_clusters':I,'mma_registers':232}
 return runner
from cutlass._mlir.dialects import llvm as bkzc_llvm,builtin as bkzc_builtin,cute_nvgpu as bkzc_nvgpu
from cutlass._mlir.dialects import cute as bkzc_cute_ir
from cutlass.cute.core import _Pointer as bkzc_Pointer
def _lP(v,loc,ip):
 if isinstance(v,int):
  v=cutlass.Int32(v)
 return v.ir_value(loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _az(asm,cons,*vals,loc=None,ip=None):
 bkzc_llvm.inline_asm(None,[_lP(v,loc,ip)for v in vals],asm,cons,has_side_effects=True,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _gh(asm,cons,*vals,loc=None,ip=None):
 return cutlass.Uint32(bkzc_llvm.inline_asm(cutlass.Uint32.mlir_type,[_lP(v,loc,ip)for v in vals],asm,cons,has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _sH(n,typ,asm,cons,*vals,loc=None,ip=None):
 F=o_m008_ir.Type.parse("!llvm.struct<("+",".join([str(typ.mlir_type)]*n)+")>")
 r=bkzc_llvm.inline_asm(F,[_lP(v,loc,ip)for v in vals],asm,cons,has_side_effects=True,loc=loc,ip=ip)
 return tuple(typ(bkzc_llvm.extractvalue(typ.mlir_type,r,[i],loc=loc,ip=ip))for i in range(n))
@qkv_gate_m128_dsl_user_op
def _ci(v,*,loc=None,ip=None):
 F=type(v)
 return F(bkzc_llvm.inline_asm(F.mlir_type,[v.ir_value(loc=loc,ip=ip)],"","=f,0,~{memory}"if F is cutlass.Float32 else"=r,0,~{memory}",has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _uA(a,dlo,dhi,acc,*,loc=None,ip=None):
 F=len(acc)
 Q=[_lP(v,loc,ip)for v in(*a,dlo,dhi)]+[v.ir_value(loc=loc,ip=ip)for v in acc]
 d="{"+",".join(f"${i}"for i in range(F))+"}"
 O=("{ .reg .b64 bd; mov.b64 bd, {$"+str(F+4)+", $"+str(F+5)+"}; wgmma.mma_async.sync.aligned.m64n"+str(2*F)+"k16.f32.bf16.bf16 "+d+", {"+",".join(f"${F + i}"for i in range(4))+"}, bd, 1, 1, 1, 0; }")
 I=",".join(["=f"]*F+["r"]*6+[str(i)for i in range(F)])
 V=o_m008_ir.Type.parse("!llvm.struct<("+",".join(["f32"]*F)+")>")
 r=bkzc_llvm.inline_asm(V,Q,O,I,has_side_effects=True,loc=loc,ip=ip)
 return tuple(cutlass.Float32(bkzc_llvm.extractvalue(cutlass.Float32.mlir_type,r,[i],loc=loc,ip=ip))for i in range(F))
def _g5(a):
 return _gh("ld.shared.u8 $0, [$1];","=r,r",a)
def _j4(a):
 return _gh("ld.shared.u32 $0, [$1];","=r,r",a)
def _CD(a):
 return _sH(2,cutlass.Uint32,"ld.shared.v2.u32 {$0,$1}, [$2];","=r,=r,r",a)
def _dt(a):
 return _sH(4,cutlass.Uint32,"ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];","=r,=r,=r,=r,r",a)
def _ts(a):
 return _sH(4,cutlass.Float32,"ld.shared.v4.f32 {$0,$1,$2,$3}, [$4];","=f,=f,=f,=f,r",a)
def _kB(a,parity):
 _az("{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra W${:uid}; }","r,r,~{memory}",a,parity)
def _nT(a,parity):
 _az("{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; ""@!p bra W${:uid}; }","r,r,~{memory}",a,parity)
def _iA(a):
 _az("mbarrier.arrive.shared::cta.b64 _, [$0];","r,~{memory}",a)
def _fg(v):
 return _gh("mov.b32 $0, $0;","=r,0",v)
def _hL(a,b,sel):
 return _gh("prmt.b32 $0, $1, $2, "+str(sel)+";","=r,r,r",a,b)
def _tq(a,b,c):
 return _gh("lop3.b32 $0, $1, $2, $3, 0xE4;","=r,r,r,r",a,b,c)
def _lQ(dst,desc,k,bar):
 _az("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1, {$2, 0}], [$3];","r,l,r,r,~{memory}",dst,desc,k,bar)
def _v_(x,rows):
 m,k=x.shape
 F,I=cuda.cuTensorMapEncodeTiled(cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,cuda.cuuint32_t(2),x.data_ptr(),[cuda.cuuint64_t(k),cuda.cuuint64_t(m)],[cuda.cuuint64_t(2*k)],[cuda.cuuint32_t(64),cuda.cuuint32_t(rows)],[cuda.cuuint32_t(1),cuda.cuuint32_t(1)],cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
 assert F==cuda.CUresult.CUDA_SUCCESS,F
 return[cutlass.Int64(v-(1<<64)if v>=1<<63 else v)for v in(int(u)for u in I.opaque)]
class bkzc_Param:
 def __init__(self,value):
  self.value=value
 def __repr__(self):
  return"bkzc_Param"
 def __extract_mlir_values__(self):
  return[self.value]
 def __new_from_mlir_values__(self,values):
  return bkzc_Param(values[0])
 def __extract_mlir_attributes__(self):
  return[o_m008_ir.DictAttr.get({"cute_nvgpu.grid_constant":o_m008_ir.UnitAttr.get()})]
 @staticmethod
 def i32(vals):
  v=bkzc_llvm.mlir_undef(o_m008_ir.Type.parse(f"!llvm.array<{len(vals)} x i32>"))
  for i,x in enumerate(vals):
   v=bkzc_llvm.insertvalue(v,cutlass.Int32(x).ir_value(),position=[i])
  return bkzc_Param(v)
 @staticmethod
 def tmap(vals):
  N=o_m008_ir.Type.parse("vector<8xi64>")
  v=bkzc_llvm.mlir_undef(o_m008_ir.Type.parse("!llvm.array<2 x vector<8xi64>>"))
  for h in range(2):
   e=bkzc_llvm.mlir_undef(N)
   for i in range(8):
    e=bkzc_llvm.insertelement(e,cutlass.Int64(vals[8*h+i]).ir_value(),cutlass.Int32(i).ir_value())
   v=bkzc_llvm.insertvalue(v,e,position=[h])
  return bkzc_Param(v)
 def ptr(self,loc,ip):
  F=bkzc_cute_ir.PtrType.get_static_typeid()
  o_m008_ir.register_value_caster(F,replace=True)(lambda v:v)
  try:
   p=bkzc_nvgpu.GetGridConstantPointerOp(self.value,loc=loc,ip=ip).operation.results[0]
  finally:
   o_m008_ir.register_value_caster(F,replace=True)(bkzc_Pointer)
  return bkzc_builtin.unrealized_conversion_cast([bkzc_llvm.PointerType.get(0)],[p],loc=loc,ip=ip)
 @qkv_gate_m128_dsl_user_op
 def load(self,idx,*,loc=None,ip=None):
  F=o_m008_ir.IntegerType.get_signless(32)
  g=bkzc_llvm.getelementptr(bkzc_llvm.PointerType.get(0),self.ptr(loc,ip),[cutlass.Int32(idx).ir_value(loc=loc,ip=ip)],[-2147483648],F,no_wrap_flags="None",loc=loc,ip=ip)
  return cutlass.Int32(bkzc_llvm.load(F,g,loc=loc,ip=ip))
 @qkv_gate_m128_dsl_user_op
 def addr(self,*,loc=None,ip=None):
  return cutlass.Int64(bkzc_llvm.ptrtoint(o_m008_ir.IntegerType.get_signless(64),self.ptr(loc,ip),loc=loc,ip=ip))
_e=4
_s=0
_iV="--ptxas-options=--register-usage-level=8"
class _om:
 pw,npre=0,0
 trig=0
 def __init__(self,m,n,k,bn,cs,cwg,sp,fmt,smaj):
  self.m,self.n,self.k,self.bn,self.cs,self.cwg,self.sp,self.fmt,self.smaj=m,n,k,bn,cs,cwg,sp,fmt,smaj
  self.kc=N=2
  self.xrel=_e
  self.nsa=k//64//N
  self.cb,self.xb=N*8192,N*bn*128
  Q=(sp-1)*4*16*bn*4
  F=(bn*144+1023)//1024*1024
  Y=(cwg-1)*128*(bn//2)*4
  I=(cs*N*4+7)//8*8
  V=cs*self.cb+F+Y+Q+(2*cs+1)*8+I+520
  O=cs+cwg
  while O>cs and V+O*(self.xb+8)>227*1024:
   O-=1
  self.xs=O
  self.o_x=cs*self.cb
  self.o_out=self.o_x+O*self.xb
  self.o_red=self.o_out+F
  self.o_recv=self.o_red+Y
  self.o_bar=self.o_recv+Q
  self.o_sizes=self.o_bar+(2*cs+1+O)*8
  self.o_tbl=self.o_sizes+I
  self.tbl_row=-(-self.nsa//sp)*(N+1)
  assert self.tbl_row<=128*cwg+32,"one table entry per thread"
  self.smem=self.o_tbl+(((self.nsa*(N+1)if smaj else k//64)+1)*4+7)//8*8
 @cute.jit
 def __call__(self,w:cute.Tensor,tbl:cute.Tensor,tm:list,y:cute.Tensor,first:list,stream:cuda.CUstream):
  self.kernel(w,tbl,bkzc_Param.i32(first),bkzc_Param.tmap(tm),y).launch(use_pdl=True,grid=(self.n//64,1,self.sp),block=(128*self.cwg+32,1,1),cluster=(1,1,self.sp),smem=self.smem,min_blocks_per_mp=1,max_number_threads=[128*self.cwg+32,1,1],stream=stream)
 @cute.jit
 def words(self,h0,h1,s0,s1,nv,f,fo:cutlass.Constexpr):
  Q=_hL(h0,h1,0x4400)
  I=(s0[0],s0[1],s0[2],s0[3],s1[0],s1[1],s1[2],s1[3])
  for q in cutlass.range_constexpr(4):
   if cutlass.const_expr(self.fmt==0):
    for h in cutlass.range_constexpr(2):
     e=Q-((nv[q]>>(4*h))&cutlass.Uint32(0x0F0F0F0F))
     Z=_tq(e<<7,I[2*q+h],cutlass.Uint32(0x80808080))
     Y=_tq(I[2*q+h],e>>1,cutlass.Uint32(0x80808080))
     f[fo+4*q+2*h]=_hL(Z,Y,0x5140)
     f[fo+4*q+2*h+1]=_hL(Z,Y,0x7362)
   else:
    N=Q+(nv[q]&cutlass.Uint32(0x87878787))
    O=Q+((nv[q]>>4)&cutlass.Uint32(0x07070707))+((nv[q]<<4)&cutlass.Uint32(0x80808080))
    f[fo+4*q]=_hL(I[2*q],N,0x5140)
    f[fo+4*q+1]=_hL(I[2*q],N,0x7362)
    f[fo+4*q+2]=_hL(I[2*q+1],O,0x5140)
    f[fo+4*q+3]=_hL(I[2*q+1],O,0x7362)
 @cute.jit
 def patch(self,cbox,size,h0,h1,f,fo:cutlass.Constexpr,o_raw,o_rawbox):
  if size==8192:
   for j in cutlass.range_constexpr(4):
    v=_dt(cbox+o_rawbox+16*j)
    for q in cutlass.range_constexpr(4):
     f[fo+4*j+q]=v[q]
  else:
   if h0>=0xC0:
    I=cbox+o_raw+(h0-0xC0)*128
    for q in cutlass.range_constexpr(4):
     f[fo+4*q]=_j4(I+32*q)
     f[fo+4*q+2]=_j4(I+32*q+16)
   if h1>=0xC0:
    I=cbox+o_raw+(h1-0xC0)*128
    for q in cutlass.range_constexpr(4):
     f[fo+4*q+1]=_j4(I+32*q)
     f[fo+4*q+3]=_j4(I+32*q+16)
 @cute.jit
 def stage(self,i,ns,t,f,accs,cs,cph,xsl,xprev,a_ring,a_full,a_empty,a_xempty,a_sizes,dlo0,dhi,o_hdr,o_s,o_n,o_raw,o_rawbox):
  _kB(a_full+8*cs,cph)
  I=a_ring+cs*self.cb
  O=_CD(a_sizes+8*cs)
  N=I+O[0]
  Z=_g5(I+o_hdr)
  ae=_g5(I+o_hdr+8)
  ag=_g5(N+o_hdr)
  ah=_g5(N+o_hdr+8)
  am=_dt(I+o_s)
  an=_dt(I+o_s+16)
  n0=_dt(I+o_n)
  ap=_dt(N+o_s)
  aq=_dt(N+o_s+16)
  n1=_dt(N+o_n)
  self.words(Z,ae,am,an,n0,f,0)
  self.words(ag,ah,ap,aq,n1,f,16)
  if O[0]!=6208:
   self.patch(I,O[0],Z,ae,f,0,o_raw,o_rawbox)
  if O[1]!=6208:
   self.patch(N,O[1],ag,ah,f,16,o_raw,o_rawbox)
  for q in cutlass.range_constexpr(32):
   f[q]=_ci(f[q])
  cute.arch.sync_warp()
  if t%32==0 and i+self.cs<ns:
   _iA(a_empty+8*cs)
  for q in cutlass.range_constexpr(self.bn):
   accs[q]=_ci(accs[q])
  cute.nvgpu.warpgroup.wait_group(0)
  for q in cutlass.range_constexpr(self.bn):
   accs[q]=_ci(accs[q])
  if i>=self.cwg and t%(128//self.xrel)==0 and i-self.cwg+self.xs<ns:
   _iA(a_xempty+8*xprev)
  cute.nvgpu.warpgroup.fence()
  al=dlo0+((xsl*self.xb)>>4)
  V=self.bn//2
  for j in cutlass.range_constexpr(self.kc):
   for kk in cutlass.range_constexpr(4):
    a=(j*4+kk)%2
    r=_uA(tuple(f[16*j+4*kk+u]for u in range(4)),al+((j*self.bn*128)>>4)+2*kk,dhi,tuple(accs[a*V+q]for q in range(V)))
    for q in cutlass.range_constexpr(V):
     accs[a*V+q]=r[q]
  cute.nvgpu.warpgroup.commit_group()
  for q in cutlass.range_constexpr(self.bn):
   accs[q]=_ci(accs[q])
  Y=cs+self.cwg
  Q=cutlass.Int32(Y>=self.cs)
  aj=xsl+self.cwg
  return Y-self.cs*Q,cph^Q,aj-self.xs*cutlass.Int32(aj>=self.xs),xsl
 @cute.jit
 def produce(self,w,tm,soff,sizes,base,a_full,a_empty,a_xempty,st0,ns):
  cs,N=self.cs,self.kc
  Y=tm.addr()
  F=N+1 if self.smaj else N
  if cutlass.const_expr(self.pw):
   for I in cutlass.range_constexpr(self.npre):
    po=soff[I*F]
    for Q in cutlass.range_constexpr(N):
     sizes[I*N+Q]=soff[I*F+Q+1]-soff[I*F+Q]
    if cutlass.const_expr(I==0):
     _iA(a_full)
    else:
     pn=soff[I*F+N]-po
     _az("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;","r,r,~{memory}",a_full+8*I,pn+self.xb)
     _az("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];","r,l,r,r,~{memory}",base+I*self.cb,(w.iterator+po).toint(),pn,a_full+8*I)
   cute.arch.griddepcontrol_wait()
   for I in cutlass.range_constexpr(self.npre):
    for Q in cutlass.range_constexpr(N):
     _lQ(base+self.o_x+I*self.xb+Q*self.bn*128,Y,((st0+I)*N+Q)*64,a_full+8*I)
  for i in range(self.npre,ns):
   s=i%cs
   if i>=cs:
    _kB(a_empty+8*s,((i//cs)-1)&1)
   Z=i%self.xs
   if i>=self.xs:
    _kB(a_xempty+8*Z,((i//self.xs)-1)&1)
   o0=soff[i*F]
   for j in cutlass.range_constexpr(N):
    sizes[s*N+j]=soff[i*F+j+1]-soff[i*F+j]
   O=soff[i*F+N]-o0
   if i==0:
    _iA(a_full)
   else:
    _az("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;","r,r,~{memory}",a_full+8*s,O+self.xb)
    _az("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];","r,l,r,r,~{memory}",base+s*self.cb,(w.iterator+o0).toint(),O,a_full+8*s)
    for j in cutlass.range_constexpr(N):
     _lQ(base+self.o_x+Z*self.xb+j*self.bn*128,Y,((st0+i)*N+j)*64,a_full+8*s)
 @cute.jit
 def consume(self,tid,rt,ks,ns,smem,base,a_full,a_empty,a_xempty,a_rbar,y):
  if cutlass.const_expr(self.pw):
   cute.arch.griddepcontrol_wait()
  O,sp,bn=self.cwg,self.sp,self.bn
  g=cute.arch.make_warp_uniform(tid//128)
  t=tid%128
  ag=cute.make_rmem_tensor(cute.make_layout(bn),cutlass.Float32)
  ag.fill(0.0)
  N=cute.make_rmem_tensor(cute.make_layout(32),cutlass.Uint32)
  Y=cute.make_rmem_tensor(cute.make_layout(32),cutlass.Uint32)
  az=cutlass.Uint32(((base+self.o_x)&0x3FFFF)>>4)|cutlass.Uint32(1<<16)
  aC=cutlass.Uint32(0x40000040)
  an=_fg(cutlass.Uint32((t//32)*16+(t%32)//4))
  aF=_fg(cutlass.Uint32(64+32*t))
  aE=_fg(cutlass.Uint32(64+4096+16*t))
  ap=_fg(cutlass.Uint32(6208+4*(t%4)))
  Q=_fg(cutlass.Uint32(64*t))
  ak=cutlass.Uint32(base)
  ae=cutlass.Uint32(base+self.o_sizes)
  ah,V,I=cutlass.Uint32(a_full),cutlass.Uint32(a_empty),cutlass.Uint32(a_xempty)
  au=g
  aw=cutlass.Int32(0)
  ay=g
  Z=cutlass.Int32(0)
  aA=(ns-O-g+2*O-1)//(2*O)
  for p in range(aA):
   i=g+p*2*O
   au,aw,ay,Z=self.stage(i,ns,t,N,ag,au,aw,ay,Z,ak,ah,V,I,ae,az,aC,an,aF,aE,ap,Q)
   for q in cutlass.range_constexpr(32):
    Y[q]=_ci(Y[q])
   au,aw,ay,Z=self.stage(i+O,ns,t,Y,ag,au,aw,ay,Z,ak,ah,V,I,ae,az,aC,an,aF,aE,ap,Q)
   for q in cutlass.range_constexpr(32):
    N[q]=_ci(N[q])
  i=g+aA*2*O
  if i<ns:
   self.stage(i,ns,t,N,ag,au,aw,ay,Z,ak,ah,V,I,ae,az,aC,an,aF,aE,ap,Q)
  cute.nvgpu.warpgroup.wait_group(0)
  for q in cutlass.range_constexpr(32):
   N[q]=_ci(N[q])
   Y[q]=_ci(Y[q])
  hb=bn//2
  F=cute.make_rmem_tensor(cute.make_layout(hb),cutlass.Float32)
  for q in cutlass.range_constexpr(hb):
   F[q]=_ci(ag[q])+_ci(ag[hb+q])
  aK=cute.make_tensor(cute.recast_ptr(smem+self.o_red,dtype=cutlass.Float32),cute.make_layout(max(1,(O-1)*128*hb)))
  if cutlass.const_expr(O>1):
   if g>0:
    for q in cutlass.range_constexpr(hb):
     aK[((g-1)*hb+q)*128+t]=F[q]
   _az("bar.sync 2, $0;","r,~{memory}",128*O)
  if g==0:
   for pp in cutlass.range_constexpr(O-1):
    for q in cutlass.range_constexpr(hb):
     F[q]=F[q]+aK[(pp*hb+q)*128+t]
   wq=t//32
   l=t%32
   aD=cutlass.Int32(1)
   if cutlass.const_expr(sp>1):
    _az("barrier.cluster.wait.acquire.aligned;","~{memory}")
    aq=cutlass.Uint32(base+self.o_recv)
    if ks!=sp-1:
     aD=cutlass.Int32(0)
     aM=_gh("mapa.shared::cluster.u32 $0, $1, $2;","=r,r,r",aq+((ks*4+wq)*16*bn+l*4)*4,sp-1)
     rb=_gh("mapa.shared::cluster.u32 $0, $1, $2;","=r,r,r",cutlass.Uint32(a_rbar),sp-1)
     for j4 in cutlass.range_constexpr(bn//8):
      _az("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$1, $2, $3, $4}, [$5];","r,f,f,f,f,r,~{memory}",aM+j4*512,F[4*j4],F[4*j4+1],F[4*j4+2],F[4*j4+3],rb)
    else:
     _nT(cutlass.Uint32(a_rbar),0)
     for pp in cutlass.range_constexpr(sp-1):
      for j4 in cutlass.range_constexpr(bn//8):
       v=_ts(aq+(((pp*4+wq)*16*bn+l*4)+j4*128)*4)
       for u in cutlass.range_constexpr(4):
        F[4*j4+u]=F[4*j4+u]+v[u]
   if aD==1:
    aQ=cute.make_tensor(cute.recast_ptr(smem+self.o_out,dtype=cutlass.BFloat16),cute.make_layout(bn*72))
    for j in cutlass.range_constexpr(bn//8):
     for q in cutlass.range_constexpr(4):
      aQ[(8*j+2*(l%4)+(q&1))*72+16*wq+l//4+8*(q>>1)]=F[4*j+q].to(cutlass.BFloat16)
    _az("bar.sync 1, 128;","~{memory}")
    aI=cutlass.Uint32(base+self.o_out)
    for it in cutlass.range_constexpr((bn*8+127)//128):
     e=t+it*128
     aH=e//8
     if e<bn*8 and aH<self.m:
      aO=(y.iterator+aH*self.n+rt*64+(e%8)*8).toint()
      _az("{ .reg .b32 a, b, c, d; ld.shared.v4.b32 {a, b, c, d}, [$0]; ""st.global.v4.b32 [$1], {a, b, c, d}; }","r,l,~{memory}",aI+aH*144+(e%8)*16,aO)
 @cute.kernel
 def kernel(self,w:cute.Tensor,tbl:cute.Tensor,first:bkzc_Param,tm:bkzc_Param,y:cute.Tensor):
  _H()
  if cutlass.const_expr(not self.pw):
   cute.arch.griddepcontrol_wait()
  if cutlass.const_expr(self.trig):
   cute.arch.griddepcontrol_launch_dependents()
  O,_,_=cute.arch.thread_idx()
  rt,_,ks=cute.arch.block_idx()
  cs,Z,aj,sp,bn=self.cs,self.kc,self.cwg,self.sp,self.bn
  ag=cutlass.Int32(0)
  ns=cutlass.Int32(self.nsa)
  if cutlass.const_expr(sp>1):
   ag=ks*self.nsa//sp
   ns=(ks+1)*self.nsa//sp-ag
  Y=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024)
  V=Y.toint()
  F=V+self.o_bar
  N=F+8*cs
  Q=F+16*cs
  I=Q+8
  ah=cute.make_tensor(cute.recast_ptr(Y+self.o_tbl,dtype=cutlass.Int32),cute.make_layout(self.tbl_row))
  ap=cute.make_tensor(cute.recast_ptr(Y+self.o_sizes,dtype=cutlass.Int32),cute.make_layout(cs*Z))
  if O==128*aj:
   am=tm.addr()
   if cutlass.const_expr(self.pw):
    aw=(w.iterator+first.load(rt*sp+ks)).toint()
    _az("prefetch.tensormap [$0];","l,~{memory}",am)
    _az("mbarrier.init.shared::cta.b64 [$0], 1;","r",F)
    _az("fence.mbarrier_init.release.cluster;","~{memory}")
    _az("mbarrier.expect_tx.shared::cta.b64 [$0], $1;","r,r,~{memory}",F,Z*8192+self.xb)
    _az("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];","r,l,r,r,~{memory}",V,aw,Z*8192,F)
   else:
    _az("prefetch.tensormap [$0];","l,~{memory}",am)
   for s in cutlass.range_constexpr(cs):
    if cutlass.const_expr(not self.pw or s>0):
     _az("mbarrier.init.shared::cta.b64 [$0], 1;","r",F+8*s)
    _az("mbarrier.init.shared::cta.b64 [$0], 4;","r",N+8*s)
   for s in cutlass.range_constexpr(self.xs):
    _az(f"mbarrier.init.shared::cta.b64 [$0], {self.xrel};","r",I+8*s)
   if cutlass.const_expr(sp>1):
    _az("mbarrier.init.shared::cta.b64 [$0], 1;","r",Q)
    al=cutlass.Int32(0)
    if ks==sp-1:
     al=cutlass.Int32((sp-1)*4*16*bn*4)
    _az("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;","r,r,~{memory}",Q,al)
   _az("fence.mbarrier_init.release.cluster;","~{memory}")
   if cutlass.const_expr(not self.pw):
    _az("mbarrier.expect_tx.shared::cta.b64 [$0], $1;","r,r,~{memory}",F,Z*8192+self.xb)
    az=(w.iterator+first.load(rt*sp+ks)).toint()
    _az("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];","r,l,r,r,~{memory}",V,az,Z*8192,F)
   if cutlass.const_expr(not self.pw):
    for j in cutlass.range_constexpr(Z):
     _lQ(V+self.o_x+j*bn*128,am,(ag*Z+j)*64,F)
  if cutlass.const_expr(self.smaj):
   if O<ns*(Z+1):
    ah[O]=tbl[(rt*sp+ks)*self.tbl_row+O]
  else:
   if O<ns*Z+1:
    ah[O]=tbl[rt*(self.k//64)+ag*Z+O]
  cute.arch.sync_threads()
  if cutlass.const_expr(sp>1):
   _az("barrier.cluster.arrive.relaxed.aligned;","~{memory}")
  if cutlass.const_expr(_s):
   if O<128*aj:
    self.consume(O,rt,ks,ns,Y,V,F,N,I,Q,y)
   elif O==128*aj:
    self.produce(w,tm,ah,ap,V,F,N,I,ag,ns)
  else:
   if O>=128*aj:
    if O==128*aj:
     self.produce(w,tm,ah,ap,V,F,N,I,ag,ns)
   else:
    self.consume(O,rt,ks,ns,Y,V,F,N,I,Q,y)
_xY={("qkv_gate",8):(9,3,3,1,False),("qkv_gate",16):(9,3,3,1,False),("qkv_gate",32):(8,2,3,1,False),("pooler",8):(9,3,2,0,True),("pooler",16):(9,3,2,0,True),("pooler",32):(8,2,2,0,True),("unpooler",32):(8,2,1,0,True),}
_lo={"qkv_gate":(2304,8192),"pooler":(4096,8192),"unpooler":(8192,4096)}
def _tr(w,fmt):
 n,k=w.shape
 N=(n//64)*(k//64)
 V=w.device
 u=(w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF).view(n//64,64,k//64,64).permute(0,2,1,3)
 u=u.reshape(N,64,64)
 e=(u>>7)&0xFF
 O=e.amax(-1)
 c7=(O>>1)-7
 if fmt==1:
  F=(c7<0)|((e.amin(-1)>>1)<c7)
 else:
  F=(O>=0xC0)|((O-e.amin(-1))>15)
 Z=F.sum(-1)
 I=Z>=16
 ag=torch.where(I,8192,6208+128*Z).to(torch.int64)
 al=torch.zeros(N+1,dtype=torch.int64,device=V)
 al[1:]=torch.cumsum(ag,0)
 ae=torch.cumsum(F.to(torch.int32),-1)-F.to(torch.int32)
 aw=torch.where(F,0xC0+ae,c7 if fmt==1 else O)
 Q=(~F)[:,:,None]
 Y=_i5(V).reshape(-1)
 if fmt==1:
  sm=torch.where(Q,u&0xFF,0).view(N,4096)[:,Y]
  g=torch.where(Q,(e>>1)-c7[:,:,None],0).view(N,4096)[:,Y].view(N,512,8)
  sg=torch.where(Q,u>>15,0).view(N,4096)[:,Y].view(N,512,8)
  ak=g[...,:4]|(sg[...,4:]<<3)|(g[...,4:]<<4)|(sg[...,:4]<<7)
 else:
  sm=torch.where(Q,((u>>15)<<7)|(u&0x7F),0).view(N,4096)[:,Y]
  d=torch.where(Q,O[:,:,None]-e,0).view(N,4096)[:,Y].view(N,512,8)
  ak=d[...,:4]|(d[...,4:]<<4)
 t=torch.zeros((N,8192),dtype=torch.uint8,device=V)
 t[:,:64]=aw.to(torch.uint8)
 t[:,64:4160]=sm.to(torch.uint8)
 t[:,4160:6208]=ak.to(torch.uint8).view(N,2048)
 ax=u.to(torch.int16).contiguous().view(torch.uint8).view(N,64,128)
 am=F&~I[:,None]
 if bool(am.any()):
  b,r=am.nonzero(as_tuple=True)
  an=(b*8192+6208+128*ae[b,r].to(torch.int64))[:,None]+torch.arange(128,device=V)[None,:]
  t.view(-1)[an.reshape(-1)]=ax[b,r].reshape(-1)
 if bool(I.any()):
  t[I]=u[I].view(-1,4096)[:,Y].to(torch.int16).contiguous().view(torch.uint8).view(-1,8192)
 ap=torch.arange(8192,device=V)[None,:]<ag[:,None]
 return torch.cat([t[ap],torch.zeros(16384,dtype=torch.uint8,device=V)]),al
def _xZ(buf,off,n,k,kc,sp):
 kt,nt=k//64,n//64
 ah=kt//kc
 ae=-(-ah//sp)
 V=off.cpu()
 F,I=[],[]
 for i in range(ae):
  for rt in range(nt):
   for ks in range(sp):
    aj=ks*ah//sp
    if i<(ks+1)*ah//sp-aj:
     for j in range(kc):
      F.append(rt*kt+(aj+i)*kc+j)
      I.append((rt*sp+ks)*ae*(kc+1)+i*(kc+1)+j)
 F=torch.tensor(F,dtype=torch.int64)
 I=torch.tensor(I,dtype=torch.int64)
 N=V[F+1]-V[F]
 Y=torch.cumsum(N,0)-N
 Q=torch.zeros(nt*sp*ae*(kc+1),dtype=torch.int64)
 Q[I]=Y
 Z=(I%(kc+1))==kc-1
 Q[I[Z]+1]=Y[Z]+N[Z]
 O=buf.device
 ag=int(N.sum())
 aq=(torch.repeat_interleave(V[F].to(O)-Y.to(O),N.to(O),output_size=ag)+torch.arange(ag,device=O))
 an=torch.cat([buf[aq],torch.zeros(16384,dtype=torch.uint8,device=O)])
 Q=Q.view(nt*sp,ae*(kc+1))
 return an,Q.to(torch.int32).reshape(-1).to(O),Q[:,0].tolist()
def _i3(layer,m,n,k):
 O,Q,N,V,I=_xY[(layer,m)]
 F=_om(m,n,k,m,O,Q,N,V,I)
 if(layer,m)in _zH:
  F.pw,F.npre=1,min(O,F.nsa//N,_aq)
 Y=(n//64)*N*F.tbl_row if I else(n//64)*(k//64)+1
 return F,n*k*2+16384,Y,(n//64)*N
def _h4(op,wlen,tlen,ncta):
 def fake(dtype,shape):
  return cute.runtime.make_fake_tensor(dtype,shape,stride=(1,)if len(shape)==1 else(shape[1],1),assumed_align=16)
 F=(op,fake(cutlass.Uint8,(wlen,)),fake(cutlass.Int32,(tlen,)),[cutlass.Int64(0)]*16,fake(cutlass.BFloat16,(op.m,op.n)),[cutlass.Int32(0)]*ncta,make_fake_stream())
 I=_iV if isinstance(op,_om)else""
 return cute.compile(*F,options=I)if I else cute.compile(*F)
def _eE(layer,m,weight,trig=0):
 n,k=_lo[layer]
 F,Y,V,O=_i3(layer,m,n,k)
 if trig:
  F.trig=trig
 N,Q=_tr(weight[:n].contiguous(),F.fmt)
 if F.smaj:
  N,I,first=_xZ(N,Q,n,k,F.kc,F.sp)
 else:
  kt=k//64
  first=[int(Q[rt*kt+(ks*F.nsa//F.sp)*F.kc])for rt in range(n//64)for ks in range(F.sp)]
  I=Q.to(torch.int32)
 Z=torch.zeros(Y,dtype=torch.uint8,device=weight.device)
 Z[:N.numel()]=N
 I=I.contiguous()
 assert I.numel()==V and len(first)==O
 fn=_h4(F,Y,V,O)
 wt,tt=from_dlpack(Z,assumed_align=16),from_dlpack(I,assumed_align=16)
 def runner(x):
  y=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
  fn(wt,tt,_v_(x,m),from_dlpack(y,assumed_align=16),first,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.keep=(Z,I,F)
 runner.packed_bytes=N.numel()-16384
 return runner
def _ve(weight,m=None,n=None,k=None):
 return _eE("qkv_gate",8,weight)
def _vf(weight,m=None,n=None,k=None):
 return _eE("qkv_gate",16,weight)
def _vg(weight,m=None,n=None,k=None):
 return _eE("qkv_gate",32,weight)
def _wW(weight,m=None,n=None,k=None):
 return _eE("pooler",8,weight)
def _wX(weight,m=None,n=None,k=None):
 return _eE("pooler",16,weight)
def _wY(weight,m=None,n=None,k=None):
 return _eE("pooler",32,weight)
def _vl(weight,m=None,n=None,k=None):
 return _eE("unpooler",32,weight)
class _xp(_om):
 def __init__(self,m,n,k,cs):
  self.m,self.n,self.k,self.cs,self.fmt=m,n,k,cs,1
  self.slot=2*8192+128*128
  self.o_recv=cs*self.slot
  self.o_bar=self.o_recv+128*64*4
  self.o_tbl=self.o_bar+(2*cs+3)*8
  self.smem=self.o_tbl+2*132*4
 @cute.jit
 def __call__(self,w:cute.Tensor,tbl:cute.Tensor,tm:list,y:cute.Tensor,first:list,stream:cuda.CUstream):
  self.kernel(w,tbl,bkzc_Param.i32(first),bkzc_Param.tmap(tm),y).launch(use_pdl=True,grid=(self.n//128,2,1),block=(288,1,1),cluster=(1,2,1),smem=self.smem,min_blocks_per_mp=1,stream=stream)
 @cute.jit
 def decode(self,i,f,a_ring,a_full,sz,o_hdr,o_s,o_n,o_raw,o_rawbox):
  s=i%self.cs
  _kB(a_full+8*s,(i//self.cs)&1)
  F=a_ring+s*self.slot
  I=_g5(F+o_hdr)
  N=_g5(F+o_hdr+8)
  Q=_dt(F+o_s)
  V=_dt(F+o_s+16)
  O=_dt(F+o_n)
  self.words(I,N,Q,V,O,f,0)
  if sz!=6208:
   self.patch(F,sz,I,N,f,0,o_raw,o_rawbox)
 @cute.jit
 def issue(self,i,f,acc,d0,dhi):
  N=d0+(((i%self.cs)*self.slot)>>4)
  for q in cutlass.range_constexpr(16):
   f[q]=_ci(f[q])
  for q in cutlass.range_constexpr(64):
   acc[q]=_ci(acc[q])
  cute.nvgpu.warpgroup.fence()
  for I in cutlass.range_constexpr(4):
   r=_uA(tuple(f[4*I+u]for u in range(4)),N+2*I,dhi,tuple(acc[q]for q in range(64)))
   for q in cutlass.range_constexpr(64):
    acc[q]=r[q]
  cute.nvgpu.warpgroup.commit_group()
  for q in cutlass.range_constexpr(64):
   acc[q]=_ci(acc[q])
 @cute.jit
 def step(self,i,f,fo,acc,ns,t,so,a_ring,a_full,a_empty,d0,dhi,o_hdr,o_s,o_n,o_raw,o_rawbox):
  self.decode(i,f,a_ring,a_full,so[i+1]-so[i],o_hdr,o_s,o_n,o_raw,o_rawbox)
  self.issue(i,f,acc,d0,dhi)
  cute.nvgpu.warpgroup.wait_group(1)
  for q in cutlass.range_constexpr(64):
   acc[q]=_ci(acc[q])
  for q in cutlass.range_constexpr(16):
   fo[q]=_ci(fo[q])
  if i-1+self.cs<ns and t%32==0:
   _iA(a_empty+8*((i-1)%self.cs))
 @cute.kernel
 def kernel(self,w:cute.Tensor,tbl:cute.Tensor,first:bkzc_Param,tm:bkzc_Param,y:cute.Tensor):
  _H()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  Y,_,_=cute.arch.thread_idx()
  p,ks,_=cute.arch.block_idx()
  cs,kt=self.cs,self.k//64
  ap=ks*(kt//2)
  ns=(ks+1)*kt//2-ap
  au=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024)
  N=au.toint()
  F=N+self.o_bar
  Q=F+8*cs
  ae=Q+8*cs
  Z=cute.make_tensor(cute.recast_ptr(au+self.o_tbl,dtype=cutlass.Int32),cute.make_layout(264))
  if Y==256:
   _az("prefetch.tensormap [$0];","l,~{memory}",tm.addr())
   for s in cutlass.range_constexpr(cs):
    _az("mbarrier.init.shared::cta.b64 [$0], 1;","r",F+8*s)
    _az("mbarrier.init.shared::cta.b64 [$0], 8;","r",Q+8*s)
   _az("mbarrier.init.shared::cta.b64 [$0], 1;","r",ae)
   _az("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;","r,r,~{memory}",ae,128*64*4)
   _az("fence.mbarrier_init.release.cluster;","~{memory}")
   _az("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;","r,r,~{memory}",F,2*8192+128*128)
   aQ=p*2+ks
   for r in cutlass.range_constexpr(2):
    aV=(w.iterator+first.load(2*aQ+r)).toint()
    _az("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];","r,l,r,r,~{memory}",N+r*8192,aV,8192,F)
   _lQ(N+2*8192,tm.addr(),ap*64,F)
  if Y<=ns:
   Z[Y]=tbl[2*p*kt+ap+Y]
   Z[132+Y]=tbl[(2*p+1)*kt+ap+Y]
  cute.arch.sync_threads()
  _az("barrier.cluster.arrive.relaxed.aligned;","~{memory}")
  if Y>=256:
   if Y==256:
    aK=tm.addr()
    for i in range(1,ns):
     s=i%cs
     if i>=cs:
      _kB(Q+8*s,((i//cs)-1)&1)
     a0=Z[i]
     a1=Z[132+i]
     n0=Z[i+1]-a0
     n1=Z[132+i+1]-a1
     _az("mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;","r,r,~{memory}",F+8*s,n0+n1+128*128)
     _az("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];","r,l,r,r,~{memory}",N+s*self.slot,(w.iterator+a0).toint(),n0,F+8*s)
     _az("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];","r,l,r,r,~{memory}",N+s*self.slot+8192,(w.iterator+a1).toint(),n1,F+8*s)
     _lQ(N+s*self.slot+2*8192,aK,(ap+i)*64,F+8*s)
  else:
   g=cute.arch.make_warp_uniform(Y//128)
   t=Y%128
   I=cute.make_rmem_tensor(cute.make_layout(64),cutlass.Float32)
   I.fill(0.0)
   fa=cute.make_rmem_tensor(cute.make_layout(16),cutlass.Uint32)
   fb=cute.make_rmem_tensor(cute.make_layout(16),cutlass.Uint32)
   so=cute.make_tensor(Z.iterator+g*132,cute.make_layout(132))
   ag=cutlass.Uint32(N+g*8192)
   V,ak=cutlass.Uint32(F),cutlass.Uint32(Q)
   ah=_fg(cutlass.Uint32((t//32)*16+(t%32)//4))
   ay=_fg(cutlass.Uint32(64+32*t))
   ax=_fg(cutlass.Uint32(64+4096+16*t))
   aj=_fg(cutlass.Uint32(6208+4*(t%4)))
   O=_fg(cutlass.Uint32(64*t))
   d0=cutlass.Uint32(((N+2*8192)&0x3FFFF)>>4)|cutlass.Uint32(1<<16)
   aw=cutlass.Uint32(0x40000040)
   self.decode(0,fa,ag,V,so[1]-so[0],ah,ay,ax,aj,O)
   self.issue(0,fa,I,d0,aw)
   for pi in range((ns-1)//2):
    i=1+2*pi
    self.step(i,fb,fa,I,ns,t,so,ag,V,ak,d0,aw,ah,ay,ax,aj,O)
    self.step(i+1,fa,fb,I,ns,t,so,ag,V,ak,d0,aw,ah,ay,ax,aj,O)
   i=1+2*((ns-1)//2)
   if i<ns:
    self.decode(i,fb,ag,V,so[i+1]-so[i],ah,ay,ax,aj,O)
    self.issue(i,fb,I,d0,aw)
   cute.nvgpu.warpgroup.wait_group(0)
   for q in cutlass.range_constexpr(64):
    I[q]=_ci(I[q])
   _az("bar.sync 1, 256;","~{memory}")
   _az("barrier.cluster.wait.acquire.aligned;","~{memory}")
   am=cutlass.Uint32(N+self.o_recv)
   if g!=ks:
    aL=_gh("mapa.shared::cluster.u32 $0, $1, $2;","=r,r,r",am+t*16,1-ks)
    rb=_gh("mapa.shared::cluster.u32 $0, $1, $2;","=r,r,r",cutlass.Uint32(ae),1-ks)
    for j4 in cutlass.range_constexpr(16):
     _az("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$1, $2, $3, $4}, [$5];","r,f,f,f,f,r,~{memory}",aL+j4*2048,I[4*j4],I[4*j4+1],I[4*j4+2],I[4*j4+3],rb)
   else:
    _nT(cutlass.Uint32(ae),0)
    for j4 in cutlass.range_constexpr(16):
     v=_ts(am+(j4*128+t)*16)
     for u in cutlass.range_constexpr(4):
      I[4*j4+u]=I[4*j4+u]+v[u]
    wq=t//32
    l=t%32
    aU=cute.make_tensor(cute.recast_ptr(au,dtype=cutlass.BFloat16),cute.make_layout(2*128*72))
    for j in cutlass.range_constexpr(16):
     for q in cutlass.range_constexpr(4):
      aU[g*(128*72)+(8*j+2*(l%4)+(q&1))*72+16*wq+l//4+8*(q>>1)]=I[4*j+q].to(cutlass.BFloat16)
    _az("bar.sync 2, 128;","~{memory}")
    aE=cutlass.Uint32(N+g*128*144)
    for it in cutlass.range_constexpr(8):
     e=t+it*128
     aJ=e//8
     aR=(y.iterator+aJ*self.n+p*128+g*64+(e%8)*8).toint()
     _az("{ .reg .b32 a, b, c, d; ld.shared.v4.b32 {a, b, c, d}, [$0]; ""st.global.v4.b32 [$1], {a, b, c, d}; }","r,l,~{memory}",aE+aJ*144+(e%8)*16,aR)
def _la(m,n,k):
 return _xp(m,n,k,6),n*k*2+16384,(n//64)*(k//64)+1,(n//128)*2*2
def _vm(weight,m=None,n=None,k=None):
 n,k=_lo["unpooler"]
 op,N,Y,I=_la(128,n,k)
 F,Q=_tr(weight[:n].contiguous(),1)
 O=k//64
 oc=Q.cpu()
 first=[int(oc[t])for p in range(n//128)for ks in range(2)for t in((2*p)*O+ks*O//2,(2*p+1)*O+ks*O//2)]
 Z=torch.zeros(N,dtype=torch.uint8,device=weight.device)
 Z[:F.numel()]=F
 V=Q.to(torch.int32).contiguous()
 fn=_h4(op,N,Y,I)
 wt,tt=from_dlpack(Z,assumed_align=16),from_dlpack(V,assumed_align=16)
 def runner(x):
  y=torch.empty((128,n),dtype=torch.bfloat16,device=x.device)
  fn(wt,tt,_v_(x,128),from_dlpack(y,assumed_align=16),first,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.keep=(Z,V,op)
 runner.packed_bytes=F.numel()-16384
 return runner
@qkv_gate_m128_dsl_user_op
def _dM(ptr,ty,*,loc=None,ip=None):
 t,c,O=('f32','f','ld.global.L1::no_allocate.v4.f32')if ty is cutlass.Float32 else('i32','r','ld.global.nc.v4.u32')
 F=qkv_gate_m128_llvm.inline_asm(o_m008_ir.Type.parse(f'!llvm.struct<({t},{t},{t},{t})>'),[ptr.toint(loc=loc,ip=ip).ir_value(loc=loc,ip=ip)],O+' {$0,$1,$2,$3}, [$4];',f'={c},={c},={c},={c},l',has_side_effects=True,loc=loc,ip=ip)
 return tuple(ty(qkv_gate_m128_llvm.extractvalue(ty.mlir_type,F,[i],loc=loc,ip=ip))for i in range(4))
@qkv_gate_m128_dsl_user_op
def _kK(a,b,c,*,loc=None,ip=None):
 return cutlass.Float32(qkv_gate_m128_llvm.inline_asm(cutlass.Float32.mlir_type,[cutlass.Float32(v).ir_value(loc=loc,ip=ip)for v in(a,b,c)],'fma.rn.f32 $0, $1, $2, $3;','=f,f,f,f',loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _qb(u,*,loc=None,ip=None):
 return cutlass.Float32(qkv_gate_m128_llvm.bitcast(cutlass.Float32.mlir_type,cutlass.Uint32(u).ir_value(loc=loc,ip=ip),loc=loc,ip=ip))
class _nY:
 def __init__(self,n,k):
  self.n,self.k=(n,k)
 @cute.jit
 def __call__(self,w:cute.Tensor,x:cute.Tensor,y:cute.Tensor,stream:cuda.CUstream):
  self.kernel(w,x,y).launch(use_pdl=True,grid=(self.n,1,1),block=(256,1,1),min_blocks_per_mp=1,max_number_threads=(256,1,1),stream=stream)
 @cute.kernel
 def kernel(self,w:cute.Tensor,x:cute.Tensor,y:cute.Tensor):
  _H()
  I,_,_=cute.arch.thread_idx()
  Q,_,_=cute.arch.block_idx()
  N=self.k//4
  Y=[]
  for j in cutlass.range_constexpr(4):
   for h in cutlass.range_constexpr(2):
    Y.append(_dM(w.iterator+Q*self.k+j*N+I*8+4*h,cutlass.Float32))
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  Z=[]
  for j in cutlass.range_constexpr(4):
   Z.append(_dM(x.iterator+j*N+I*8,cutlass.Uint32))
  F=cutlass.Float32(0.0)
  for j in cutlass.range_constexpr(4):
   for e in cutlass.range_constexpr(8):
    u=Z[j][e//2]
    xf=_qb(u<<16)if e%2==0 else _qb(u&cutlass.Uint32(0xFFFF0000))
    F=_kK(Y[2*j+e//4][e%4],xf,F)
  for o in cutlass.range_constexpr(5):
   F=F+cute.arch.shuffle_sync_bfly(F,offset=16>>o)
  O=utils.SmemAllocator().allocate_tensor(cutlass.Float32,cute.make_layout(8))
  if I%32==0:
   O[I//32]=F
  cute.arch.sync_threads()
  if I==0:
   v=cutlass.Float32(0.0)
   for q in cutlass.range_constexpr(8):
    v=v+O[q]
   y[0,Q]=v
def _w0(weight,m=None,n=None,k=None):
 m=1 if m is None else int(m)
 n=256 if n is None else int(n)
 k=8192 if k is None else int(k)
 if m!=1 or n!=weight.shape[0]or k!=weight.shape[1]or k%2048:
  raise ValueError('router m1: m 1, the whole weight, k a multiple of 2048')
 if weight.dtype!=torch.float32 or not weight.is_cuda:
  raise ValueError('router weights must be CUDA FP32')
 w=weight.contiguous()
 cw=from_dlpack(w,assumed_align=16)
 F=torch.empty((m,k),dtype=torch.bfloat16,device=w.device)
 I=torch.empty((m,n),dtype=torch.float32,device=w.device)
 fn=cute.compile(_nY(n,k),cw,from_dlpack(F,assumed_align=16),from_dlpack(I,assumed_align=16),make_fake_stream())
 def runner(x):
  if tuple(x.shape)!=(m,k)or x.dtype!=torch.bfloat16 or x.device!=w.device:
   raise ValueError('router m1: activation shape/dtype/device mismatch')
  y=torch.empty((m,n),dtype=torch.float32,device=x.device)
  fn(cw,from_dlpack(x.contiguous(),assumed_align=16),from_dlpack(y,assumed_align=16),cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 return runner
def _xo():
 f=cute.runtime.make_fake_tensor
 return[(_nY(256,8192),(f(cutlass.Float32,(256,8192),stride=(8192,1),assumed_align=16),f(cutlass.BFloat16,(1,8192),stride=(8192,1),assumed_align=16),f(cutlass.Float32,(1,256),stride=(256,1),assumed_align=16),make_fake_stream()))]
_q2={8:1,16:2}
@qkv_gate_m128_dsl_user_op
def _bg(asm,cons,ins,n=0,ty=cutlass.Uint32,side=True,*,loc=None,ip=None):
 F=[v.ir_value(loc=loc,ip=ip)for v in ins]
 if n==0:
  qkv_gate_m128_llvm.inline_asm(None,F,asm,cons,has_side_effects=True,loc=loc,ip=ip)
  return None
 N=ty.mlir_type if n==1 else o_m008_ir.Type.parse('!llvm.struct<('+','.join([str(ty.mlir_type)]*n)+')>')
 I=qkv_gate_m128_llvm.inline_asm(N,F,asm,cons,has_side_effects=side,loc=loc,ip=ip)
 if n==1:
  return ty(I)
 return tuple(ty(qkv_gate_m128_llvm.extractvalue(ty.mlir_type,I,[i],loc=loc,ip=ip))for i in range(n))
def _AX(ptr):
 return _bg('ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',[ptr.toint()],4)
def _io(addr):
 return _bg('ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,r',[addr],4)
def _zd(dst,src,nbytes,bar):
 _bg('cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];','r,l,r,r,~{memory}',[dst,src.toint(),cutlass.Int32(nbytes),bar])
def _qf(bar,parity):
 _bg('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra W${:uid}; }','r,r,~{memory}',[bar,cutlass.Int32(parity)])
def _ip(a0,a1,a2,a3,b0,b1,c):
 return _bg('mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',[a0,a1,a2,a3,b0,b1,*c],4,cutlass.Float32)
def _q3(a,b):
 return _bg('add.ftz.f32 $0, $1, $2;','=f,f,f',[a,b],1,cutlass.Float32,False)
def _qe(addr,rank):
 return _bg('mapa.shared::cluster.u32 $0, $1, $2;','=r,r,r',[addr,rank],1,cutlass.Int32)
class _Ai:
 def __init__(self,m,nt):
  self.m,self.nt=m,nt
  self.tok=8*nt
  self.p=20
  self.q=(self.tok*16+7)//8
  self.part=65536
  self.inbox=self.part+16*self.tok*self.p*4
  self.bar=(self.inbox+8*self.q*4+7)//8*8
  self.nel=m*16
  assert m==self.tok and self.nel%8==0 and self.nel<=512
 @cute.jit
 def __call__(self,w:cute.Tensor,x:cute.Tensor,y:cute.Tensor,stream:cuda.CUstream):
  self.kernel(w,x,y).launch(use_pdl=True,grid=(1,16,8),block=(512,1,1),cluster=(1,1,8),smem=self.bar+40,min_blocks_per_mp=2,stream=stream)
 @cute.kernel
 def kernel(self,w:cute.Tensor,x:cute.Tensor,y:cute.Tensor):
  _H()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  F,_,_=cute.arch.thread_idx()
  _,rt,ks=cute.arch.block_idx()
  wk,V=F//32,F%32
  g,t=V//4,V%4
  me=_bg('mov.u32 $0, %cluster_ctarank;','=r',[],1,cutlass.Int32)
  sm=cute.arch.get_dyn_smem(cutlass.Float32,alignment=128)
  O=sm.toint()
  Y=cute.make_tensor(sm+self.part//4,cute.make_layout(16*self.tok*self.p))
  Z=cute.make_tensor(sm+self.inbox//4,cute.make_layout(8*self.q))
  N=O+self.bar
  if F==0:
   for c in cutlass.range_constexpr(5):
    _bg('mbarrier.init.shared::cta.b64 [$0], $1;','r,r',[N+8*c,cutlass.Int32(1)])
   _bg('fence.mbarrier_init.release.cluster;','~{memory}',[])
   az=w.iterator+(rt*256+ks*32)*2048
   for c in cutlass.range_constexpr(4):
    _bg('mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;','r,r,~{memory}',[N+8*c,cutlass.Int32(16384)])
    _zd(O+c*16384,az+c*16384,16384,N+8*c)
   _bg('mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;','r,r,~{memory}',[N+32,cutlass.Int32(self.nel*4)])
  s0=(ks*16+wk)*2
  b=[]
  for j in cutlass.range_constexpr(self.nt):
   xp=x.iterator+(j*8+g)*8192+s0*32+8*t
   b.append([_AX(xp+s*32)for s in range(2)])
  _bg('barrier.cluster.arrive.relaxed.aligned;','~{memory}',[])
  _bg('barrier.cluster.wait.acquire.aligned;','~{memory}',[])
  _qf(N+8*(wk//4),0)
  I=[[cutlass.Float32(0.0)]*4 for _ in range(self.nt)]
  for s in cutlass.range_constexpr(2):
   u=O+wk*4096+s*2048+V*16
   h0,h1=_io(u),_io(u+512)
   o0,o1=_io(u+1024),_io(u+1536)
   for j in cutlass.range_constexpr(self.nt):
    Q=b[j][s]
    I[j]=_ip(h0[0],h1[0],h0[1],h1[1],Q[0],Q[1],I[j])
    I[j]=_ip(h0[2],h1[2],h0[3],h1[3],Q[2],Q[3],I[j])
    I[j]=_ip(o0[0],o1[0],o0[1],o1[1],Q[0],Q[1],I[j])
    I[j]=_ip(o0[2],o1[2],o0[3],o1[3],Q[2],Q[3],I[j])
  for j in cutlass.range_constexpr(self.nt):
   for r in cutlass.range_constexpr(4):
    Y[wk*self.tok*self.p+(j*8+2*t+r%2)*self.p+g+8*(r//2)]=I[j][r]
  cute.arch.sync_threads()
  if F<self.nel:
   an=F//16*self.p+F%16
   v=Y[an]
   for q in cutlass.range_constexpr(1,16):
    v=_q3(v,Y[q*self.tok*self.p+an])
   am=F%8
   _bg('st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [$0], $1, [$2];','r,f,r,~{memory}',[_qe(O+self.inbox+(me*self.q+F//8)*4,am),v,_qe(N+32,am)])
  _qf(N+32,0)
  if F*8+me<self.nel:
   v=Z[F]
   for q in cutlass.range_constexpr(1,8):
    v=_q3(v,Z[q*self.q+F])
   e=F*8+me
   y[e//16,rt*16+e%16]=v
def _ze(w:torch.Tensor)->torch.Tensor:
 F=w.to(torch.bfloat16)
 I=(w-F.float()).to(torch.bfloat16)
 n,k=w.shape
 return torch.cat([t.view(n//16,2,8,k//32,4,8).permute(0,3,1,2,4,5).reshape(n//16,k//32,512)for t in(F,I)],dim=2).contiguous().view(torch.uint8).view(-1)
def _o5(weight,mm,m,n,k):
 m=mm if m is None else int(m)
 n=256 if n is None else int(n)
 k=8192 if k is None else int(k)
 if m!=mm or(n,k)!=(256,8192)or tuple(weight.shape)!=(n,k):
  raise ValueError(f'router m{mm}: m {mm}, the whole [256, 8192] weight')
 if weight.dtype!=torch.float32 or not weight.is_cuda:
  raise ValueError('router weights must be CUDA FP32')
 h8=_ze(weight.contiguous())
 cw=from_dlpack(h8,assumed_align=16)
 F=torch.empty((m,k),dtype=torch.bfloat16,device=h8.device)
 I=torch.empty((m,n),dtype=torch.float32,device=h8.device)
 fn=cute.compile(_Ai(m,_q2[m]),cw,from_dlpack(F,assumed_align=16),from_dlpack(I,assumed_align=16),make_fake_stream())
 def runner(x):
  if tuple(x.shape)!=(m,k)or x.dtype!=torch.bfloat16 or x.device!=h8.device:
   raise ValueError('router rk8: activation shape/dtype/device mismatch')
  y=torch.empty((m,n),dtype=torch.float32,device=x.device)
  fn(cw,from_dlpack(x.contiguous(),assumed_align=16),from_dlpack(y,assumed_align=16),cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 return runner
def _w1(weight,m=None,n=None,k=None):
 return _o5(weight,8,m,n,k)
def _w2(weight,m=None,n=None,k=None):
 return _o5(weight,16,m,n,k)
import cutlass._mlir.dialects.cute_nvgpu as router_rz_cnv
_he={32:(16,10,1,13,0,False),128:(32,5,2,8,3,True),256:(64,8,1,8,6,True)}
def _br(asm,cons,vals,res=(),loc=None,ip=None):
 F=[v.ir_value(loc=loc,ip=ip)for v in vals]
 if not res:
  qkv_gate_m128_llvm.inline_asm(None,F,asm,cons,has_side_effects=True,loc=loc,ip=ip)
  return None
 if len(res)==1:
  return res[0](qkv_gate_m128_llvm.inline_asm(res[0].mlir_type,F,asm,cons,has_side_effects=True,loc=loc,ip=ip))
 N=o_m008_ir.Type.parse('!llvm.struct<('+','.join(str(t.mlir_type)for t in res)+')>')
 r=qkv_gate_m128_llvm.inline_asm(N,F,asm,cons,has_side_effects=True,loc=loc,ip=ip)
 return tuple(t(qkv_gate_m128_llvm.extractvalue(t.mlir_type,r,[i],loc=loc,ip=ip))for i,t in enumerate(res))
@qkv_gate_m128_dsl_user_op
def _bQ(p,*,loc=None,ip=None):
 return cutlass.Uint32(p.toint(loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _b2(asm,*,loc=None,ip=None):
 _br(asm,'~{memory}',[],loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _wp(desc,*,loc=None,ip=None):
 _br('prefetch.tensormap [$0];','l,~{memory}',[desc],loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _q5(bar,count,*,loc=None,ip=None):
 _br('mbarrier.init.shared::cta.b64 [$0], $1;','r,r',[_bQ(bar),cutlass.Int32(count)],loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _my(bar,nbytes,*,loc=None,ip=None):
 _br('mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;','r,r,~{memory}',[_bQ(bar),cutlass.Int32(nbytes)],loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _o6(bar,*,loc=None,ip=None):
 _br('mbarrier.arrive.shared::cta.b64 _, [$0];','r,~{memory}',[_bQ(bar)],loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _is(addr,phase,*,loc=None,ip=None):
 _br('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra W${:uid}; }','r,r,~{memory}',[cutlass.Uint32(addr),cutlass.Uint32(phase)],loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _q4(dst,src,nbytes,bar,*,loc=None,ip=None):
 _br('cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];','r,l,r,r,~{memory}',[_bQ(dst),src.toint(loc=loc,ip=ip),cutlass.Int32(nbytes),_bQ(bar)],loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _rX(dst,desc,c0,c1,bar,*,loc=None,ip=None):
 _br('cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3}], [$4];','r,l,r,r,r,~{memory}',[_bQ(dst),desc,cutlass.Int32(c0),cutlass.Int32(c1),_bQ(bar)],loc=loc,ip=ip)
def _cj(atom,bar):
 p=router_rz_cnv.get_tma_desc_addr(o_m008_ir.Type.parse('!cute.ptr<!cute_nvgpu.tma_descriptor_tiled, generic, align<64>>'),atom._trait.unpack(tma_bar_ptr=bar))
 return cutlass.Int64(router_rz_cnv.cast_tma_desc_to_integer(o_m008_ir.IntegerType.get_signless(64),p.value))
@qkv_gate_m128_dsl_user_op
def _qh(da,db,scale_d,acc,*,loc=None,ip=None):
 n=len(acc)
 d='{'+','.join(f'${i}'for i in range(n))+'}'
 N=f'{{ .reg .pred p; setp.ne.b32 p, ${n + 2}, 0; wgmma.mma_async.sync.aligned.m64n{2 * n}k16.f32.bf16.bf16 {d}, ${n}, ${n + 1}, p, 1, 1, 0, 0; }}'
 I=','.join(['=f']*n+['l','l','r']+[str(i)for i in range(n)])
 return _br(N,I,[cutlass.Uint64(da),cutlass.Uint64(db),cutlass.Int32(scale_d),*acc],(cutlass.Float32,)*n,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _iq(v,*,loc=None,ip=None):
 return _br('','=f,0,~{memory}',[v],(cutlass.Float32,),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _ny(p,v,*,loc=None,ip=None):
 return _br('atom.global.add.u32 $0, [$1], $2;','=r,l,r,~{memory}',[p.toint(loc=loc,ip=ip),cutlass.Int32(v)],(cutlass.Int32,),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _Al(p,gen,*,loc=None,ip=None):
 _br('{ .reg .pred p; .reg .b32 v; S${:uid}: ld.acquire.gpu.global.b32 v, [$0]; setp.le.s32 p, v, $1; @p bra S${:uid}; }','l,r,~{memory}',[p.toint(loc=loc,ip=ip),cutlass.Int32(gen)],loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _zg(p,*,loc=None,ip=None):
 _br('st.global.v4.f32 [$0], {$1, $1, $1, $1};','l,f,~{memory}',[p.toint(loc=loc,ip=ip),cutlass.Float32(0.0)],loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _Aj(p,*,loc=None,ip=None):
 return _br('ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];','=f,=f,=f,=f,r',[_bQ(p)],(cutlass.Float32,)*4,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _Ak(p,v,*,loc=None,ip=None):
 _br('red.global.add.v4.f32 [$0], {$1, $2, $3, $4};','l,f,f,f,f,~{memory}',[p.toint(loc=loc,ip=ip),*v],loc=loc,ip=ip)
def _dl(p):
 a=p.toint().to(cutlass.Uint64)
 return(a&262143)>>4|cutlass.Uint64(1)<<16|cutlass.Uint64(64)<<32|cutlass.Uint64(1)<<62
class _ls:
 def __init__(self,m,cfg):
  self.m=m
  self.bn,self.s,self.kc,self.split,self.d,self.lean=cfg
  self.kt=8192//64
  self.wstage=self.kc*16384
  self.xb=self.bn*128
  self.stage=self.wstage+self.kc*self.xb
  self.tiles=(m+self.bn-1)//self.bn
  self.bars=max(self.s*self.stage,self.bn*68*4)
  self.smem=self.bars+2*self.s*8
 @cute.jit
 def __call__(self,w:cute.Tensor,x:cute.Tensor,y:cute.Tensor,tcnt:cute.Tensor,stream:cuda.CUstream):
  I=cute.tile_to_shape(sm90_utils.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR,cutlass.BFloat16,64),cutlass.BFloat16),(self.bn,64),(0,1))
  F=pooler_m128_cpasync.make_tiled_tma_atom(pooler_m128_cpasync.CopyBulkTensorTileG2SOp(),x,I,(self.bn,64)).atom
  self.kernel(w,F,y,tcnt).launch(use_pdl=True,grid=(self.tiles,4,self.split),block=(256,1,1),smem=self.smem,min_blocks_per_mp=1,stream=stream)
 @cute.kernel
 def kernel(self,w:cute.Tensor,atom:cute.CopyAtom,y:cute.Tensor,tcnt:cute.Tensor):
  _H(True)
  if cutlass.const_expr(self.m!=128):
   cute.arch.griddepcontrol_wait()
   cute.arch.griddepcontrol_launch_dependents()
  O,_,_=cute.arch.thread_idx()
  tb,rt,ks=cute.arch.block_idx()
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024)
  F=cute.recast_ptr(sm+self.bars,dtype=cutlass.Uint64)
  Q=F+self.s
  ap=self.kt//self.kc
  an=ks*ap//self.split*self.kc
  aq=(ks+1)*ap//self.split-ks*ap//self.split
  au=cutlass.min(self.m-tb*self.bn,self.bn)
  if O==0:
   _wp(_cj(atom,F))
   for s in cutlass.range_constexpr(self.s):
    _q5(F+s,1)
    _q5(Q+s,1)
   _b2('fence.mbarrier_init.release.cluster;')
  cute.arch.sync_threads()
  if O<128:
   if O==0:
    am=_cj(atom,F)
    i0=0
    if cutlass.const_expr(self.m==128):
     for i in cutlass.range_constexpr(self.d):
      _my(F+i,self.stage)
      _q4(sm+i*self.stage,w.iterator+(rt*self.kt+an+i*self.kc)*16384,self.wstage,F+i)
     cute.arch.griddepcontrol_wait()
     cute.arch.griddepcontrol_launch_dependents()
     for i in cutlass.range_constexpr(self.d):
      for Y in cutlass.range_constexpr(self.kc):
       _rX(sm+i*self.stage+self.wstage+Y*self.xb,am,(an+i*self.kc+Y)*64,tb*self.bn,F+i)
     i0=self.d
    for i in range(i0,aq):
     s=i%self.s
     if i>=self.s:
      _is(_bQ(Q+s),(i//self.s-1)&1)
     if cutlass.const_expr(self.d>0):
      if i>=self.d:
       _is(_bQ(F+(i-self.d)%self.s),(i-self.d)//self.s&1)
     kt=an+i*self.kc
     st=sm+s*self.stage
     _my(F+s,self.stage)
     _q4(st,w.iterator+(rt*self.kt+kt)*16384,self.wstage,F+s)
     for Y in cutlass.range_constexpr(self.kc):
      _rX(st+self.wstage+Y*self.xb,am,(kt+Y)*64,tb*self.bn,F+s)
   elif O>=32:
    if cutlass.const_expr(self.m==128):
     cute.arch.griddepcontrol_wait()
     cute.arch.griddepcontrol_launch_dependents()
    t=O-32
    tc=tcnt.iterator+2*(rt*self.tiles+tb)
    aB=cutlass.Int32(0)
    if t==0:
     aB=_ny(tc,1)//self.split
    if ks==0:
     for e in range(t,au*16,96):
      _zg(y.iterator+(tb*self.bn+e//16)*256+rt*64+4*(e%16))
     _b2('membar.gl;')
     _b2('bar.sync 2, 96;')
     if t==0:
      _ny(tc+1,1)
    if t==0:
     _Al(tc+1,aB)
    if O<64:
     _b2('bar.warp.sync -1;')
     _b2('bar.arrive 3, 160;')
  else:
   N=self.bn//2
   I=cute.make_rmem_tensor(cute.make_layout(N),cutlass.Float32)
   al=_bQ(F)
   d0=(_bQ(sm)&262143)>>4|65536
   hi=cutlass.Uint64(1073741888)<<32
   s=cutlass.Int32(0)
   ph=cutlass.Int32(0)
   aj=cutlass.Int32(0)
   for i in range(aq):
    if cutlass.const_expr(self.lean):
     _is(al+8*s,ph)
    else:
     s=i%self.s
     _is(_bQ(F+s),i//self.s&1)
    for q in cutlass.range_constexpr(N):
     I[q]=_iq(I[q])
    _b2('wgmma.fence.sync.aligned;')
    for Y in cutlass.range_constexpr(self.kc):
     if cutlass.const_expr(self.lean):
      aA=d0+cutlass.Uint32(s*self.stage>>4)
      da=aA+Y*16384//16
      db=aA+(self.wstage+Y*self.xb)//16
     else:
      st=sm+s*self.stage
      da=_dl(st+Y*16384)
      db=_dl(st+self.wstage+Y*self.xb)
     for k in cutlass.range_constexpr(4):
      ag=1
      if cutlass.const_expr(Y==0 and k==0):
       ag=cutlass.Int32(i>0)
      for h in cutlass.range_constexpr(2):
       if cutlass.const_expr(self.lean):
        v=_qh(hi|(da+512*h+2*k).to(cutlass.Uint64),hi|(db+2*k).to(cutlass.Uint64),ag if h==0 else 1,tuple(I[q]for q in range(N)))
       else:
        v=_qh(da+512*h+2*k,db+2*k,ag if h==0 else 1,tuple(I[q]for q in range(N)))
       for q in cutlass.range_constexpr(N):
        I[q]=v[q]
    _b2('wgmma.commit_group.sync.aligned;')
    for q in cutlass.range_constexpr(N):
     I[q]=_iq(I[q])
    _b2('wgmma.wait_group.sync.aligned 1;')
    for q in cutlass.range_constexpr(N):
     I[q]=_iq(I[q])
    if i>0 and i-1+self.s<aq and O%128==0:
     if cutlass.const_expr(self.lean):
      _o6(Q+aj)
     else:
      _o6(Q+(i-1)%self.s)
    if cutlass.const_expr(self.lean):
     aj=s
     s=s+1
     if s==self.s:
      s=cutlass.Int32(0)
      ph=ph^1
   _b2('wgmma.wait_group.sync.aligned 0;')
   for q in cutlass.range_constexpr(N):
    I[q]=_iq(I[q])
   _b2('bar.sync 1, 128;')
   aw=cute.make_tensor(cute.recast_ptr(sm,dtype=cutlass.Float32),cute.make_layout(self.bn*68))
   t=O%128
   l=t%32
   aN=16*(t//32)+l//4
   for j in cutlass.range_constexpr(self.bn//8):
    for q in cutlass.range_constexpr(4):
     aw[(8*j+2*(l%4)+q%2)*68+aN+8*(q//2)]=I[4*j+q]
   _b2('bar.sync 1, 128;')
   _b2('bar.sync 3, 160;')
   for e in range(O-128,au*16,128):
    aC=e//16
    r=4*(e%16)
    _Ak(y.iterator+(tb*self.bn+aC)*256+rt*64+r,_Aj(aw.iterator+aC*68+r))
def _n3(w):
 n,k=w.shape
 t=w.view(n//64,64,k//64,8,8).permute(0,2,1,3,4)
 r=torch.arange(64,device=w.device)
 c=torch.arange(8,device=w.device)
 return t[:,:,r[:,None],c[None,:]^(r[:,None]&7)].contiguous().view(n,k)
def _q6(weight):
 F=weight.to(torch.bfloat16)
 I=(weight-F.float()).to(torch.bfloat16)
 n,k=F.shape
 return torch.stack((_n3(F).view(n//64,k//64,4096),_n3(I).view(n//64,k//64,4096)),dim=2).contiguous()
def _qg(m,tiles):
 f=cute.runtime.make_fake_tensor
 return(f(cutlass.Uint8,(256*8192*4,),stride=(1,),assumed_align=16),f(cutlass.BFloat16,(m,8192),stride=(8192,1),assumed_align=16),f(cutlass.Float32,(m,256),stride=(256,1),assumed_align=16),f(cutlass.Int32,(2*tiles*4,),stride=(1,),assumed_align=16),make_fake_stream())
def _kL(weight,mm,m,n,k):
 m,n,k=mm if m is None else int(m),256 if n is None else int(n),8192 if k is None else int(k)
 if(m,n,k)!=(mm,256,8192)or weight.dtype!=torch.float32 or not weight.is_cuda or tuple(weight.shape)!=(n,k):
  raise ValueError(f'router m{mm}: the CUDA FP32 [256, 8192] router weight at m {mm}')
 F=_ls(m,_he[m])
 if F.tiles*4*F.split>torch.cuda.get_device_properties(weight.device).multi_processor_count:
  raise ValueError(f'router m{m}: the split-K grid must be co-resident')
 wp=_q6(weight.contiguous()).view(-1).view(torch.uint8)
 I=torch.zeros(2*F.tiles*4,dtype=torch.int32,device=weight.device)
 cw,ct=from_dlpack(wp,assumed_align=16),from_dlpack(I,assumed_align=16)
 N=torch.empty((m,k),dtype=torch.bfloat16,device=weight.device)
 O=torch.empty((m,n),dtype=torch.float32,device=weight.device)
 fn=cute.compile(F,cw,from_dlpack(N,assumed_align=16),from_dlpack(O,assumed_align=16),ct,make_fake_stream())
 def runner(x):
  if tuple(x.shape)!=(m,k)or x.dtype!=torch.bfloat16 or x.device!=wp.device:
   raise ValueError(f'router m{m}: activation shape/dtype/device mismatch')
  y=torch.empty((m,n),dtype=torch.float32,device=x.device)
  fn(cw,from_dlpack(x.contiguous(),assumed_align=16),from_dlpack(y,assumed_align=16),ct,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.state=(wp,I)
 return runner
def _w3(weight,m=None,n=None,k=None):
 return _kL(weight,32,m,n,k)
def _w4(weight,m=None,n=None,k=None):
 return _kL(weight,128,m,n,k)
def _w5(weight,m=None,n=None,k=None):
 return _kL(weight,256,m,n,k)
def _zf():
 return[(_ls(m,F),_qg(m,(m+F[0]-1)//F[0]))for m,F in _he.items()]
def _P(asm,cons,*vals,res=None,loc=None,ip=None):
 F=[v.ir_value(loc=loc,ip=ip)for v in vals]
 if res is None:
  qkv_gate_m128_llvm.inline_asm(None,F,asm,cons,has_side_effects=True,loc=loc,ip=ip)
  return None
 if len(res)==1:
  return res[0](qkv_gate_m128_llvm.inline_asm(res[0].mlir_type,F,asm,cons,has_side_effects=True,loc=loc,ip=ip))
 N=o_m008_ir.Type.parse('!llvm.struct<('+','.join(str(t.mlir_type)for t in res)+')>')
 r=qkv_gate_m128_llvm.inline_asm(N,F,asm,cons,has_side_effects=True,loc=loc,ip=ip)
 return tuple(t(qkv_gate_m128_llvm.extractvalue(t.mlir_type,r,[i],loc=loc,ip=ip))for i,t in enumerate(res))
def _e0(p,loc=None,ip=None):
 return cutlass.Uint32(p.toint(loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _hM(bar,phase,*,loc=None,ip=None):
 _P('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra W${:uid}; }','r,r,~{memory}',_e0(bar,loc,ip),cutlass.Uint32(phase),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _qZ(dst,src,bar,nbytes,*,loc=None,ip=None):
 pooler_m128_nvvm.cp_async_bulk_shared_cluster_global(dst.to_llvm_ptr(loc=loc,ip=ip),src.to_llvm_ptr(loc=loc,ip=ip),bar.to_llvm_ptr(loc=loc,ip=ip),cutlass.Int32(nbytes).ir_value(loc=loc,ip=ip),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _Eh(v,*,loc=None,ip=None):
 t=type(v)
 return _P('','=f,0'if t==cutlass.Float32 else'=r,0',v,res=(t,),loc=loc,ip=ip)
def _g6(acc,n):
 for i in range(n):
  acc[i]=_Eh(acc[i])
@qkv_gate_m128_dsl_user_op
def _on(da,db,acc,*,loc=None,ip=None):
 n=len(acc)
 d='{'+','.join('$'+str(i)for i in range(n))+'}'
 N=f'wgmma.mma_async.sync.aligned.m64n{2 * n}k16.f32.bf16.bf16 {d}, ${n}, ${n + 1}, 1, 1, 1, 0, 0;'
 F=','.join(['=f']*n+['l','l']+[str(i)for i in range(n)])
 return _P(N,F,cutlass.Uint64(da),cutlass.Uint64(db),*acc,res=(cutlass.Float32,)*n,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _nu(src,dst,*,loc=None,ip=None):
 _P('{ .reg .b32 a,b,c,d; ld.shared.v4.b32 {a,b,c,d}, [$0]; st.global.v4.b32 [$1], {a,b,c,d}; }','r,l,~{memory}',_e0(src,loc,ip),dst.toint(loc=loc,ip=ip),loc=loc,ip=ip)
def _kC(rows):
 F=sm90_utils.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR,cutlass.BFloat16,64),cutlass.BFloat16)
 return cute.tile_to_shape(F,(rows,64),(0,1))
@qkv_gate_m128_dsl_user_op
def _j5(dst,desc,c0,c1,bar,*,loc=None,ip=None):
 _P('cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3}], [$4];','r,l,r,r,r,~{memory}',_e0(dst,loc,ip),desc,cutlass.Int32(c0),cutlass.Int32(c1),_e0(bar,loc,ip),loc=loc,ip=ip)
def _cM():
 return cuda.CUstream(torch.cuda.current_stream().cuda_stream)
def _R(dtype,shape,align=16):
 F,s=[],1
 for d in reversed(shape):
  F.insert(0,s)
  s*=d
 return cute.runtime.make_fake_tensor(dtype,tuple(shape),stride=tuple(F),assumed_align=align)
class _p4:
 def __init__(self,m,n,k):
  self.m,self.n,self.k=m,n,k
  self.kt=k//64
  self.xb=m*128
  self.xs=self.kt*8192
  self.os=self.xs+self.kt*self.xb
  self.bars=self.os+m*144+(-(m*144))%1024
  self.smem=self.bars+8*self.kt//2
 @cute.jit
 def __call__(self,w:cute.Tensor,x:cute.Tensor,y:cute.Tensor,stream:cuda.CUstream):
  I=_kC(self.m)
  F,N=pooler_m128_cpasync.make_tiled_tma_atom(pooler_m128_cpasync.CopyBulkTensorTileG2SOp(),x,I,(self.m,64))
  self.kernel(w,F,N,I,y).launch(use_pdl=True,grid=(self.n//64,1,1),block=(128,1,1),smem=self.smem,stream=stream)
 @cute.kernel
 def kernel(self,w:cute.Tensor,atom:cute.CopyAtom,tx:cute.Tensor,sl:cute.ComposedLayout,y:cute.Tensor):
  _H()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  N,_,_=cute.arch.thread_idx()
  b,_,_=cute.arch.block_idx()
  O=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024)
  F=cute.recast_ptr(O+self.bars,dtype=cutlass.Uint64)
  nb=self.kt//2
  if N==0:
   for i in cutlass.range_constexpr(nb):
    cute.arch.mbarrier_init(F+i,1)
   cute.arch.mbarrier_init_fence()
  cute.arch.sync_threads()
  if N==0:
   Y=_cj(atom,F)
   for i in cutlass.range_constexpr(nb):
    cute.arch.mbarrier_arrive_and_expect_tx(F+i,2*(8192+self.xb))
    _qZ(O+i*16384,w.iterator+b*(self.kt*8192)+i*16384,F+i,16384)
    for j in cutlass.range_constexpr(2):
     _j5(O+self.xs+(2*i+j)*self.xb,Y,(2*i+j)*64,0,F+i)
  I=cute.make_rmem_tensor(cute.make_layout(self.m//2),cutlass.Float32)
  I.fill(0.0)
  cute.nvgpu.warpgroup.fence()
  for i in cutlass.range_constexpr(nb):
   _hM(F+i,0)
   for j in cutlass.range_constexpr(2):
    kk=2*i+j
    da=_dl(O+kk*8192)
    db=_dl(O+self.xs+kk*self.xb)
    for q in cutlass.range_constexpr(4):
     v=_on(da+2*q,db+2*q,tuple(I[r]for r in range(self.m//2)))
     for r in cutlass.range_constexpr(self.m//2):
      I[r]=v[r]
    cute.nvgpu.warpgroup.commit_group()
    cute.nvgpu.warpgroup.wait_group(1)
  cute.nvgpu.warpgroup.wait_group(0)
  _g6(I,self.m//2)
  ag=N//32
  V=N%32
  al=cute.make_tensor(cute.recast_ptr(O+self.os,dtype=cutlass.BFloat16),cute.make_layout(self.m*72))
  for j in cutlass.range_constexpr(self.m//8):
   for q in cutlass.range_constexpr(4):
    al[(8*j+2*(V%4)+q%2)*72+16*ag+V//4+8*(q//2)]=I[4*j+q].to(cutlass.BFloat16)
  cute.arch.sync_threads()
  for z in range(N,self.m*8,128):
   t=z//8
   ch=z%8
   _nu(O+self.os+t*144+ch*16,y.iterator+t*self.n+b*64+ch*8)
def _tC(w):
 n,k=w.shape
 t=w.view(n//64,64,k//64,8,8).permute(0,2,1,3,4)
 r=torch.arange(64,device=w.device)
 c=torch.arange(8,device=w.device)
 return t[:,:,r[:,None],c[None,:]^(r[:,None]&7)].contiguous().view(-1).view(torch.uint8)
def _w7(weight,m=None,n=None,k=None):
 m,n,k=32 if m is None else int(m),8192 if n is None else int(n),1024 if k is None else int(k)
 if(m,n,k)!=(32,8192,1024)or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(n,k):
  raise ValueError('o_m032: the BF16 o matrix at m 32')
 F=_tC(weight.contiguous())
 cw=from_dlpack(F,assumed_align=16)
 I=_p4(m,n,k)
 N=torch.zeros((m,k),dtype=torch.bfloat16,device=weight.device)
 O=torch.empty((m,n),dtype=torch.bfloat16,device=weight.device)
 fn=cute.compile(I,cw,from_dlpack(N,assumed_align=16),from_dlpack(O,assumed_align=16),_cM())
 def runner(x):
  y=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
  fn(cw,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),_cM())
  return y
 return runner
_a6,_c1,_du,_jt=cutlass.Uint32,cutlass.Int32,cutlass.Float32,cutlass.Int64
_cN,_kD=4,66
def _eF(res,asm,cons,*vals,loc=None,ip=None):
 F=[v.ir_value(loc=loc,ip=ip)for v in vals]
 if len(res)==1:
  return res[0](qkv_gate_m128_llvm.inline_asm(res[0].mlir_type,F,asm,cons,loc=loc,ip=ip))
 N=o_m008_ir.Type.parse('!llvm.struct<('+','.join(str(t.mlir_type)for t in res)+')>')
 r=qkv_gate_m128_llvm.inline_asm(N,F,asm,cons,loc=loc,ip=ip)
 return tuple(t(qkv_gate_m128_llvm.extractvalue(t.mlir_type,r,[i],loc=loc,ip=ip))for i,t in enumerate(res))
@qkv_gate_m128_dsl_user_op
def _or(addr,*,loc=None,ip=None):
 return _eF((_a6,)*2,'ld.global.nc.v2.u32 {$0,$1}, [$2];','=r,=r,l',_jt(addr),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _os(p,*,loc=None,ip=None):
 return _P('{ .reg .pred q; .reg .b32 m; setp.ne.b32 q, $1, 0; vote.sync.ballot.b32 m, q, 0xffffffff; ''popc.b32 $0, m; }','=r,r',_c1(p),res=(_a6,),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _k3(a,b,sel,*,loc=None,ip=None):
 return _eF((_a6,),f'prmt.b32 $0, $1, $2, {sel};','=r,r,r',a,b,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _B2(v,*,loc=None,ip=None):
 return _eF((_a6,),'shf.l.wrap.b32 $0, $1, $1, 4;','=r,r',v,loc=loc,ip=ip)
def _rV(r,base4):
 d=[]
 for F,I,Q in((r[0],r[1],r[4]),(r[2],r[3],r[5])):
  N,O=(Q&0x87878787)+base4,(_B2(Q)&0x87878787)+base4
  d+=[_k3(F,N,0x5140),_k3(F,N,0x7362),_k3(I,O,0x5140),_k3(I,O,0x7362)]
 return d
@qkv_gate_m128_dsl_user_op
def _tA(addr,*,loc=None,ip=None):
 return _P('ld.shared.v2.u32 {$0,$1}, [$2];','=r,=r,r',_a6(addr),res=(_a6,)*2,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _tB(addr,*,loc=None,ip=None):
 return _P('ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,r',_a6(addr),res=(_a6,)*4,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _p6(addr,*,loc=None,ip=None):
 return _P('{ .reg .b16 h; ld.shared.b16 h, [$1]; cvt.f32.bf16 $0, h; }','=f,r',_a6(addr),res=(_du,),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _g7(addr,*,loc=None,ip=None):
 return _P('ld.shared.v2.f32 {$0,$1}, [$2];','=f,=f,r',_a6(addr),res=(_du,)*2,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _ot(addr,v0,v1,*,loc=None,ip=None):
 _P('st.shared.v2.f32 [$0], {$1,$2};','r,f,f,~{memory}',_a6(addr),v0,v1,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _p7(addr,*,loc=None,ip=None):
 _P('st.shared.v4.u32 [$0], {0,0,0,0};','r,~{memory}',_a6(addr),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _nw(addr,*,loc=None,ip=None):
 _P('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], 0; @!p bra W${:uid}; }','r,~{memory}',_a6(addr),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _p8(a,db,acc,*,loc=None,ip=None):
 n=len(acc)
 d='{'+','.join('$'+str(i)for i in range(n))+'}'
 N=(f'wgmma.mma_async.sync.aligned.m64n{2 * n}k16.f32.bf16.bf16 {d}, {{${n},${n + 1},${n + 2},${n + 3}}}, 'f'${n + 4}, 1, 1, 1, 0;')
 I=','.join(['=f']*n+['r']*4+['l']+[str(i)for i in range(n)])
 return _P(N,I,*a,cutlass.Uint64(db),*acc,res=(cutlass.Float32,)*n,loc=loc,ip=ip)
class _Dw:
 def __init__(self,m,n,k):
  self.m,self.n,self.k=m,n,k
  self.S=k//32
  self.NC=self.S//_cN
  self.cb=4*_cN*768
  self.xb=m*128
  self.xc=_cN//2
  self.o_c=1024
  self.o_x=self.o_c+-(-m*_kD*8//1024)*1024
  self.o_w=self.o_x+(k//64)*self.xb
  self.smem=self.o_w+self.NC*self.cb
  self.rb=256+self.NC*self.cb
  assert m%8==0 and m<=32 and n%64==0 and k%(32*_cN)==0 and self.NC<=128
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,base4:cutlass.Uint32,stream:cuda.CUstream):
  I=_kC(self.m)
  F,N=pooler_m128_cpasync.make_tiled_tma_atom(pooler_m128_cpasync.CopyBulkTensorTileG2SOp(),x,I,(self.m,64))
  self.kernel(wb,F,N,I,y,base4).launch(use_pdl=True,grid=(self.n//64,1,1),block=(160,1,1),smem=self.smem,stream=stream)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,atom:cute.CopyAtom,tx:cute.Tensor,sl:cute.ComposedLayout,y:cute.Tensor,base4:cutlass.Uint32):
  _H()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  Q,_,_=cute.arch.thread_idx()
  b,_,_=cute.arch.block_idx()
  F,I=Q%32,Q//32
  Y=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024)
  sb=_e0(Y)
  N=cute.recast_ptr(Y,dtype=cutlass.Uint64)
  CH,NC,CS=_cN,self.NC,_kD
  if Q==0:
   for i in cutlass.range_constexpr(NC):
    cute.arch.mbarrier_init(N+i,1)
   cute.arch.mbarrier_init_fence()
  cute.arch.sync_threads()
  if Q==0:
   aq=_cj(atom,N)
   for i in cutlass.range_constexpr(NC):
    cute.arch.mbarrier_arrive_and_expect_tx(N+i,self.cb+self.xc*self.xb)
    for j in cutlass.range_constexpr(self.xc):
     _j5(Y+self.o_x+(self.xc*i+j)*self.xb,aq,(self.xc*i+j)*64,0,N+i)
    _qZ(Y+self.o_w+i*self.cb,wb.iterator+b*self.rb+256+i*self.cb,N+i,self.cb)
  O=cute.make_rmem_tensor(cute.make_layout(self.m//2),_du)
  O.fill(0.0)
  if I==4:
   e0,e1=_or(wb.iterator.toint()+_jt(b*self.rb+F*8))
   for q in cutlass.range_constexpr(-(-self.m*CS//64)):
    if q*32+F<self.m*CS//2:
     _p7(sb+self.o_c+(q*32+F)*16)
   az=_c1(_os(((e0>>31)!=0).to(_c1)))
   xr=sb+self.o_x+(F//8)*1024+(F%8)*128
   for e in cutlass.range(0,az,unroll=1):
    p=_a6(cute.arch.shuffle_sync(e0,e))
    tv=_a6(cute.arch.shuffle_sync(e1,e))
    st,ln,iv=(p>>16)&31,(p>>4)&31,p&15
    _nw(sb+(st//CH)*8)
    kk=st*32+((iv>>2)&1)*16+((iv>>1)&1)*8+(ln&3)*2+(iv&1)
    aG=((p>>24)&3)*16+(ln>>2)+(iv>>3)*8
    wt=_eF((_du,),'mov.b32 $0, $1;','=f,r',tv<<16)
    wd=_eF((_du,),'mov.b32 $0, $1;','=f,r',tv&0xFFFF0000)
    if F<self.m:
     xv=_p6(xr+(kk>>6)*self.xb+((((kk>>3)&7)^(F%8))<<4)+(kk&7)*2)
     ca=sb+self.o_c+(F*CS+aG)*8
     ct,cd=_g7(ca)
     _ot(ca,ct+wt*xv,cd+wd*xv)
  else:
   sw=sb+self.o_w+I*(CH*768)
   cute.nvgpu.warpgroup.fence()
   for i in cutlass.range_constexpr(NC):
    _hM(N+i,0)
    dd=[]
    for c in cutlass.range_constexpr(CH):
     ub=sw+i*self.cb+c*768
     dd+=_rV(_tB(ub+F*16)+_tA(ub+512+F*8),base4)
    cute.nvgpu.warpgroup.fence()
    for c in cutlass.range_constexpr(CH):
     s=i*CH+c
     d=dd[8*c:8*c+8]
     for h in cutlass.range_constexpr(2):
      db=_dl(Y+self.o_x+(s//2)*self.xb)+2*(2*(s%2)+h)
      v=_p8([d[2*h],d[4+2*h],d[2*h+1],d[5+2*h]],db,tuple(O[q]for q in range(self.m//2)))
      for q in cutlass.range_constexpr(self.m//2):
       O[q]=v[q]
    cute.nvgpu.warpgroup.commit_group()
    cute.nvgpu.warpgroup.wait_group(1)
   cute.nvgpu.warpgroup.wait_group(0)
   _g6(O,self.m//2)
  cute.arch.sync_threads()
  aF=cute.make_tensor(cute.recast_ptr(Y+self.o_x,dtype=cutlass.BFloat16),cute.make_layout(self.m*72))
  if I<4:
   cv=[]
   for j in cutlass.range_constexpr(self.m//8):
    for q in cutlass.range_constexpr(4):
     ah=8*j+2*(F%4)+q%2
     cv.append(_g7(sb+self.o_c+(ah*CS+16*I+F//4+8*(q//2))*8))
   for j in cutlass.range_constexpr(self.m//8):
    for q in cutlass.range_constexpr(4):
     ah=8*j+2*(F%4)+q%2
     ct,cd=cv[4*j+q]
     aF[ah*72+16*I+F//4+8*(q//2)]=((O[4*j+q]-cd)+ct).to(cutlass.BFloat16)
  cute.arch.sync_threads()
  for z in range(Q,self.m*8,160):
   t=z//8
   ch=z%8
   _nu(Y+self.o_x+t*144+ch*16,y.iterator+t*self.n+b*64+ch*8)
def _p5(w):
 n,k=w.shape
 T,S=n//16,k//32
 NC=S//_cN
 aq=w.view(T,2,8,S,2,2,4,2).permute(0,3,2,6,1,4,5,7).reshape(T,S,32,16)
 Q=aq.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 hi,aw=Q>>8,Q&0xFF
 Y,V=hi&0x7F,hi>>7
 ay=torch.bincount(Y.flatten(),minlength=128)
 I=int(torch.stack([ay[i:i+8].sum()for i in range(121)]).argmax())
 o=(Y-I).clamp(0,7)
 aD=(Y<I)|(Y>I+7)
 am=torch.cat([(o[...,G:G+4]|(V[...,G+4:G+8]<<3)|(o[...,[G+5,G+6,G+7,G+4]]<<4)|(V[...,G:G+4]<<7))for G in(0,8)],dim=-1).to(torch.uint8)
 au=torch.cat([aw.to(torch.uint8).reshape(T,S,512),am.reshape(T,S,256)],dim=-1)
 Z,ji,li,ii=aD.nonzero(as_tuple=True)
 F=Z//4
 ae=torch.bincount(F,minlength=T//4)
 if Z.numel()and int(ae.max())>32:
  return None
 ag=(1<<31)|((Z%4)<<24)|(ji<<16)|(li<<4)|ii
 an=((((V<<7)|(I+o))<<8)|aw)[Z,ji,li,ii]
 aj=Q[Z,ji,li,ii].to(torch.int64)|(an.to(torch.int64)<<16)
 O=torch.argsort(F*4096+ji*4+Z%4)
 F,ag,aj=F[O],ag[O],aj[O]
 ah=torch.arange(F.numel(),device=w.device)-(torch.cumsum(ae,0)-ae)[F]
 N=torch.zeros(T//4,32,2,dtype=torch.int64,device=w.device)
 N[F,ah,0]=ag.to(torch.int64)
 N[F,ah,1]=aj
 N=torch.where(N>=2**31,N-2**32,N).to(torch.int32)
 ax=au.view(T//4,4,NC,_cN,768).permute(0,2,1,3,4).reshape(T//4,NC*4*_cN*768)
 aF=torch.cat([N.view(torch.uint8).view(T//4,256),ax],dim=1)
 return aF.contiguous().view(-1),I*0x01010101
def _kE(m,n,k):
 return(_R(cutlass.Uint8,(n*k*3//2+n//64*256,)),_R(cutlass.BFloat16,(m,k)),_R(cutlass.BFloat16,(m,n)),cutlass.Uint32(0),cuda.CUstream(0))
def _BQ(weight,m=None,n=None,k=None):
 m,n,k=32 if m is None else int(m),8192 if n is None else int(n),1024 if k is None else int(k)
 if(m,n,k)!=(32,8192,1024)or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(n,k):
  raise ValueError('o_m032: the BF16 o matrix at m 32')
 p=_p5(weight.contiguous())
 if p is None:
  return _w7(weight,m,n,k)
 I,F=p
 fn=cute.compile(_Dw(m,n,k),*_kE(m,n,k))
 cwb,b4=from_dlpack(I,assumed_align=16),cutlass.Uint32(F)
 def runner(x):
  y=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
  fn(cwb,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),b4,_cM())
  return y
 runner.keep=I
 return runner
_lX={"o_m016":(8192,1024,2,2,1,4,2),"unpooler_m016":(8192,4096,2,2,2,2,1)}
_a2=1024
_bT,_er,_e3=cutlass.Int32,cutlass.Uint32,cutlass.Float32
_lY='mbarrier.init.shared.b64 [$0], $1;'
_wq='fence.mbarrier_init.release.cluster;'
_lW='{ .reg .b64 st; mbarrier.arrive.expect_tx.shared.b64 st, [$0], $1; }'
_lV='{ .reg .b64 st; mbarrier.arrive.shared.b64 st, [$0]; }'
def _nB(asm,cons,*vals,res,loc=None,ip=None):
 F=[v.ir_value(loc=loc,ip=ip)for v in vals]
 if len(res)==1:
  return res[0](qkv_gate_m128_llvm.inline_asm(res[0].mlir_type,F,asm,cons,loc=loc,ip=ip))
 N=o_m008_ir.Type.parse('!llvm.struct<('+','.join(str(t.mlir_type)for t in res)+')>')
 r=qkv_gate_m128_llvm.inline_asm(N,F,asm,cons,loc=loc,ip=ip)
 return tuple(t(qkv_gate_m128_llvm.extractvalue(t.mlir_type,r,[i],loc=loc,ip=ip))for i,t in enumerate(res))
@qkv_gate_m128_dsl_user_op
def _fH(asm,*v,loc=None,ip=None):
 _P(asm,','.join(['r']*len(v)+['~{memory}']),*[_bT(a)for a in v],loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _ro(bar,par,*,loc=None,ip=None):
 _P('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1, $2; @!p bra W${:uid}; }','r,r,r,~{memory}',_bT(bar),_bT(par),_bT(0x989680),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _yc(bar,par,*,loc=None,ip=None):
 _P('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra W${:uid}; }','r,r,~{memory}',_bT(bar),_bT(par),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _sS(dst,src,nbytes,bar,*,loc=None,ip=None):
 _P('cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];','r,l,r,r,~{memory}',_bT(dst),cutlass.Int64(src),_bT(nbytes),_bT(bar),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _yb(dst,desc,c2,bar,*,loc=None,ip=None):
 _P('cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3, $4}], [$5];','r,l,r,r,r,r,~{memory}',_bT(dst),desc,_bT(0),_bT(0),_bT(c2),_bT(bar),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _e4(addr,n,t,w=32,*,loc=None,ip=None):
 F=','.join('$'+str(i)for i in range(n))
 I=f'ld.shared{"" if n == 1 else ".v" + str(n)}.{"f" if t is _e3 else "u"}{w} '
 I+=(F if n==1 else'{'+F+'}')+f', [${n}];'
 return _P(I,','.join(['=f'if t is _e3 else'=r']*n)+',r',_bT(addr),res=(t,)*n,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _q7(addr,*v,loc=None,ip=None):
 F=','.join('$'+str(i+1)for i in range(len(v)))
 _P(f'st.shared{"" if len(v) == 1 else ".v" + str(len(v))}.f32 [$0], '+(F if len(v)==1 else'{'+F+'}')+';','r,'+','.join(['f']*len(v))+',~{memory}',_bT(addr),*v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _D2(addr,*,loc=None,ip=None):
 return _P('ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,r',_bT(addr),res=(_er,)*4,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _Ek(c,a,b0,b1,*,loc=None,ip=None):
 return _nB('mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',*a,b0,b1,*c,res=(_e3,)*4,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _o7(a,b,sel,*,loc=None,ip=None):
 return _nB(f'prmt.b32 $0, $1, $2, {sel};','=r,r,r',a,b,res=(_er,),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _Am(a,b,c,*,loc=None,ip=None):
 return _nB('lop3.b32 $0, $1, $2, $3, 0xD8;','=r,r,r,r',a,b,_er(c),res=(_er,),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _tY(u,*,loc=None,ip=None):
 return _nB('mov.b32 $0, $1;','=f,r',_er(u),res=(_e3,),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _Ej(a,b,c,*,loc=None,ip=None):
 return _nB('fma.rn.f32 $0, $1, $2, $3;','=f,f,f,f',a,b,c,res=(_e3,),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _An(dst,v,*,loc=None,ip=None):
 _P('{ .reg .b32 lo, hi; cvt.rn.bf16x2.f32 lo, $2, $1; cvt.rn.bf16x2.f32 hi, $4, $3; st.global.v2.b32 [$0], {lo, hi}; }','l,f,f,f,f,~{memory}',cutlass.Int64(dst),*v,loc=loc,ip=ip)
def _tE(lw0,lw1,nw,base4):
 F=_Am(nw&0x07070707,nw<<4,0x80808080)+base4
 I=_Am((nw>>4)&0x07070707,nw,0x80808080)+base4
 return[_o7(lw0,F,0x5140),_o7(lw0,F,0x7362),_o7(lw1,I,0x5140),_o7(lw1,I,0x7362)]
def _DQ(t,bq):
 I=(t>>8)&0xFF
 F=(I&0x80)|_er(cutlass.select_((I&0x7F)<bq,bq,bq+7))
 return _tY(t<<16)-_tY(((F<<8)|(t&0xFF))<<16)
class _uM:
 def __init__(self,m,n,k,nt,nwr,wsk,upw,nacc,comp):
  self.m,self.n,self.k,self.nt,self.nwr,self.wsk,self.upw,self.nacc,self.comp=m,n,k,nt,nwr,wsk,upw,nacc,comp
  self.nw=nwr*wsk
  self.r=nwr*nt*8
  self.ups=wsk*upw
  self.tu=768 if comp else 1024
  self.wby=self.nw*upw*nt*self.tu
  self.xby=self.ups*2048
  self.sst=(self.xby+self.wby+1023)//1024*1024
  self.nst=k//(self.ups*64)
  self.nesc=3 if comp else 0
  self.rp=self.r+(40-self.r%32)%32
  self.cp=self.r+1
  self.csz=(16*self.cp+3)//4*4
  self.bars=3*self.sst
  self.corr=self.bars+80
  self.tab=self.corr+self.nesc*self.csz*4
  self.smem=self.tab+(8*(_a2+1)if comp else 0)
 @cute.jit
 def __call__(self,ws:cute.Tensor,x:cute.Tensor,y:cute.Tensor,tab:cute.Tensor,pmax:cutlass.Int32,base4:cutlass.Uint32,stream:cuda.CUstream):
  N=cute.make_tensor(x.iterator,cute.make_layout((64,self.m,self.k//64),stride=(1,self.k,64)))
  I=cute.make_composed_layout(cute.make_swizzle(3,4,3),0,cute.make_layout((64,16,self.ups),stride=(1,64,1024)))
  F,_=pooler_m128_cpasync.make_tiled_tma_atom(pooler_m128_cpasync.CopyBulkTensorTileG2SOp(),N,I,(64,16,self.ups))
  self.kernel(ws,F,y,tab,pmax,base4).launch(use_pdl=True,grid=(self.n//self.r,1,1),block=((self.nw+1+self.nesc)*32,1,1),smem=self.smem,stream=stream)
 @cute.kernel
 def kernel(self,ws:cute.Tensor,atom:cute.CopyAtom,y:cute.Tensor,tab:cute.Tensor,pmax:cutlass.Int32,base4:cutlass.Uint32):
  _H()
  Z,_,_=cute.arch.thread_idx()
  ak,_,_=cute.arch.block_idx()
  Y=Z>>5
  ag=Z&31
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024)
  sb=_bT(sm.toint())
  F=sb+self.bars
  I=F+24
  N=F+48
  ae=N+8
  an=sb+self.tab
  Q=self.n//self.r*self.wby
  if Z==0:
   aj=ws.iterator.toint()+ak*self.wby
   for i in cutlass.range_constexpr(3):
    _fH(_lY,F+8*i,1)
    _fH(_lY,I+8*i,self.nw+self.nesc)
   if cutlass.const_expr(self.comp):
    _fH(_lY,N,1)
    _fH(_lY,ae,32*self.nesc)
   _fH(_wq)
   for i in cutlass.range_constexpr(min(3,self.nst)):
    _fH(_lW,F+8*i,self.xby+self.wby)
    _sS(sb+i*self.sst+self.xby,aj+i*Q,self.wby,F+8*i)
   if cutlass.const_expr(self.comp):
    _fH(_lW,N,pmax*8)
    _sS(an,tab.iterator.toint()+ak*pmax*8,pmax*8,N)
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  if Z==0:
   V=_cj(atom,cute.recast_ptr(sm+self.bars,dtype=cutlass.Uint64))
   _P('prefetch.tensormap [$0];','l,~{memory}',V)
   for i in cutlass.range_constexpr(min(3,self.nst)):
    _yb(sb+i*self.sst,V,i*self.ups,F+8*i)
  cute.arch.sync_threads()
  if Y==self.nw:
   if ag==0:
    V=_cj(atom,cute.recast_ptr(sm+self.bars,dtype=cutlass.Uint64))
    aj=ws.iterator.toint()+ak*self.wby
    for st in cutlass.range(min(3,self.nst),self.nst,1,unroll=1):
     O=st%3
     if st>=3:
      _ro(I+8*O,((st//3)-1)&1)
     s0=sb+O*self.sst
     _fH(_lW,F+8*O,self.xby+self.wby)
     _sS(s0+self.xby,aj+st*Q,self.wby,F+8*O)
     _yb(s0,V,st*self.ups,F+8*O)
   cute.arch.sync_warp()
  elif Y>self.nw:
   if cutlass.const_expr(self.comp):
    self.escapes(Y-(self.nw+1),ag,sb,F,I,N,ae,an,base4)
  else:
   self.consume(Z,Y,ag,ak,sb,F,I,ae,base4,y)
 @cute.jit
 def escapes(self,ew,lane,sb,full0,empty0,pbar,cbar,tabs,base4):
  Z=sb+self.corr+ew*(self.csz*4)
  for i in range(lane,16*self.cp,32):
   _q7(Z+4*i,_e3(0.0))
  _ro(pbar,0)
  Y=_e4(tabs,1,_bT)
  bq=base4&0xFF
  F=_bT(1)
  for V in cutlass.range(self.nst,unroll=1):
   I=V*(self.ups*64)
   O=I+self.ups*64
   N=V%3
   _ro(full0+8*N,(V//3)&1)
   if V%3!=ew:
    while F<=Y and(_e4(tabs+8*F,1,_bT)&0xFFFF)<O:
     F=F+1
   else:
    xs=sb+N*self.sst
    Q,ey=_e4(tabs+8*F,2,_bT)
    while F<=Y and(Q&0xFFFF)<O:
     kk=Q&0xFFFF
     if lane<self.m and kk>=I:
      kl=kk-I
      kc=kl&63
      v=_e4(xs+(kl>>6)*2048+lane*128+(((kc>>3)^(lane&7))<<4)+(kc&7)*2,1,_er,16)
      a=Z+4*(lane*self.cp+(Q>>16))
      _q7(a,_Ej(_DQ(_er(ey),bq),_tY(v<<16),_e4(a,1,_e3)))
     F=F+1
     Q,ey=_e4(tabs+8*F,2,_bT)
   cute.arch.sync_warp()
   if lane==0:
    _fH(_lV,empty0+8*N)
  _fH(_lV,cbar)
  cute.arch.sync_warp()
 @cute.jit
 def consume(self,tid,warp,lane,cta,sb,full0,empty0,cbar,base4,y):
  F,ae,Z=self.nt,self.upw,self.tu
  wk=warp%self.wsk if self.wsk>1 else 0
  wr=warp//self.wsk if self.wsk>1 else warp
  q=lane>>3
  al=(lane&7)+8*(q&1)
  xo=[al*128+(((2*j+(q>>1))^(lane&7))<<4)for j in range(4)]
  N=cute.make_rmem_tensor(cute.make_layout(self.nacc*F*4),_e3)
  N.fill(0.0)
  for st in cutlass.range(self.nst,unroll=1):
   Q=st%3
   _yc(full0+8*Q,(st//3)&1)
   s0=sb+Q*self.sst
   for uu in cutlass.range_constexpr(ae):
    xt=s0+(wk*ae+uu)*2048
    wb=s0+self.xby+(warp*ae+uu)*F*Z
    if cutlass.const_expr(self.comp):
     lw=[_e4(wb+i*Z+lane*16,4,_er)for i in range(F)]
     cw=[_e4(wb+i*Z+512+lane*8,2,_er)for i in range(F)]
    else:
     b=[_e4(wb+i*Z+lane*32,4,_er)+_e4(wb+i*Z+lane*32+16,4,_er)for i in range(F)]
    a=[_D2(xt+xo[j])for j in range(4)]
    if cutlass.const_expr(self.comp):
     b=[_tE(lw[i][0],lw[i][1],cw[i][0],base4)+_tE(lw[i][2],lw[i][3],cw[i][1],base4)for i in range(F)]
    for j in cutlass.range_constexpr(4):
     for i in cutlass.range_constexpr(F):
      c=((uu*4+j)%self.nacc*F+i)*4
      d=_Ek([N[c+e]for e in range(4)],a[j],b[i][2*j],b[i][2*j+1])
      for e in cutlass.range_constexpr(4):
       N[c+e]=d[e]
   cute.arch.sync_warp()
   if lane==0:
    _fH(_lV,empty0+8*Q)
  if cutlass.const_expr(self.comp):
   _yc(cbar,0)
  cute.arch.barrier(barrier_id=1,number_of_threads=self.nw*32)
  for i in cutlass.range_constexpr(F):
   r0=sb+4*((wk*16+(lane>>2))*self.rp+(wr*F+i)*8+2*(lane&3))
   v=[N[i*4+e]for e in range(4)]
   for c in cutlass.range_constexpr(1,self.nacc):
    v=[v[e]+N[(c*F+i)*4+e]for e in range(4)]
   _q7(r0,v[0],v[1])
   _q7(r0+32*self.rp,v[2],v[3])
  cute.arch.barrier(barrier_id=1,number_of_threads=self.nw*32)
  for aj in range(tid,self.r//4*self.m,self.nw*32):
   tt=aj//(self.r//4)
   Y=aj%(self.r//4)*4
   v=[_e3(0.0)]*4
   for c in cutlass.range_constexpr(self.nesc):
    for e in cutlass.range_constexpr(4):
     v[e]=v[e]+_e4(sb+self.corr+4*(c*self.csz+tt*self.cp+Y+e),1,_e3)
   for w in cutlass.range_constexpr(self.wsk):
    p=_e4(sb+4*((w*16+tt)*self.rp+Y),4,_e3)
    v=[v[e]+p[e]for e in range(4)]
   _An(y.iterator.toint()+2*(tt*self.n+cta*self.r+Y),v)
def _md(w):
 n,k=w.shape
 return w.view(n//8,8,k//64,4,2,4,2).permute(0,2,1,5,3,4,6).reshape(n//8,k//64,32,16)
def _sT(w):
 n,k=w.shape
 tu=_md(w)
 N=tu.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 hi,ak=N>>8,N&0xFF
 O,ae=hi&0x7F,hi>>7
 am=torch.bincount(O.flatten(),minlength=128)
 F=int(torch.stack([am[b:b+8].sum()for b in range(121)]).argmax())
 o=(O-F).clamp(0,7)
 I=(O<F)|(O>F+7)
 if int(I.sum())>n*k//200:
  return None
 c8=((ae<<3)|o).to(torch.uint8)
 aj=torch.cat([c8[...,0:4]|(c8[...,4:8]<<4),c8[...,8:12]|(c8[...,12:16]<<4)],dim=-1)
 Z=torch.cat([ak.to(torch.uint8).reshape(n//8,k//64,512),aj.reshape(n//8,k//64,256)],dim=-1)
 Q=I.nonzero()
 ag=((((ae<<7)|(F+o))<<8)|ak)[I].to(torch.int16).view(torch.bfloat16).float()
 V=tu[I].float()
 if not bool(((ag+(V-ag))==V).all()):
  return None
 Y,v=Q[:,2],Q[:,3]
 an=Q[:,0]*8+(Y>>2)
 al=Q[:,1]*64+16*(v>>2)+8*((v>>1)&1)+2*(Y&3)+(v&1)
 return Z.contiguous(),F*0x01010101,an,al,N[I]
def _wr(rows,cols,wbits,n,r):
 Q=n//r
 F=rows//r
 N=torch.bincount(F,minlength=Q)
 O=int(N.max())+1 if rows.numel()else 1
 O+=O%2
 I=torch.argsort(F.long()*65536+cols.long())
 F,rows,cols,wbits=F[I],rows[I],cols[I],wbits[I]
 V=torch.zeros(Q+1,dtype=torch.long,device=rows.device)
 V[1:]=torch.cumsum(N,0)
 Z=torch.arange(F.numel(),device=rows.device)-V[F]+1
 Y=torch.zeros(Q,O,2,dtype=torch.int32,device=rows.device)
 Y[:,0,0]=N.to(torch.int32)
 Y[F,Z,0]=(((rows%r)<<16)|cols).to(torch.int32)
 Y[F,Z,1]=wbits.to(torch.int32)
 return Y,O
def _uN(tub,n,r,nt,nwr,wsk,upw):
 F=lambda v:torch.arange(v,device=tub.device)
 I=wsk*upw
 s,c=F(tub.shape[1]//I).view(-1,1,1,1,1),F(n//r).view(1,-1,1,1,1)
 w,N,t=F(nwr*wsk).view(1,1,-1,1,1),F(upw).view(1,1,1,-1,1),F(nt).view(1,1,1,1,-1)
 return tub[c*(r//8)+(w//wsk)*nt+t,s*I+(w%wsk)*upw+N].contiguous().view(-1)
def _DP(graph,weight,m,n,k):
 n0,k0,nt,O,Z,Y,ae=_lX[graph]
 m,n,k=16 if m is None else int(m),n0 if n is None else int(n),k0 if k is None else int(k)
 if(m,n,k)!=(16,n0,k0)or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(n,k):
  raise ValueError(f'{graph}: the BF16 matrix at m 16')
 w=weight.contiguous()
 r=O*nt*8
 F=_sT(w)
 V=torch.zeros(n//r*_a2*2,dtype=torch.int32,device=w.device)
 I,N=0,0
 if F is not None:
  t,I=_wr(*F[2:],n,r)
  if I>_a2:
   F,I=None,0
  else:
   V[:t.numel()]=t.view(-1)
   N=F[1]
 Q=F[0]if F is not None else _md(w).contiguous().view(torch.uint8).view(n//8,k//64,1024)
 ws=_uN(Q,n,r,nt,O,Z,Y)
 op=_uM(m,n,k,nt,O,Z,Y,ae,F is not None)
 cws,ctab=from_dlpack(ws,assumed_align=16),from_dlpack(V,assumed_align=16)
 x0=torch.zeros((m,k),dtype=torch.bfloat16,device=w.device)
 y0=torch.empty((m,n),dtype=torch.bfloat16,device=w.device)
 fn=cute.compile(op,cws,from_dlpack(x0,assumed_align=16),from_dlpack(y0,assumed_align=16),ctab,cutlass.Int32(0),cutlass.Uint32(0),_cM())
 pm,b4=cutlass.Int32(I),cutlass.Uint32(N)
 def runner(x):
  y=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
  fn(cws,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),ctab,pm,b4,_cM())
  return y
 return runner
def _BP(weight,m=None,n=None,k=None):
 return _DP("o_m016",weight,m,n,k)
import cutlass.experimental.cuda as qkv_gate_m256_tm
class _nX:
 ST=26624
 SMEM=8*26624+16*8
 @cute.jit
 def __call__(self,w:cute.Tensor,x:cute.Tensor,y:cute.Tensor,ws:cute.Tensor,cnt:cute.Tensor,stream:cuda.CUstream):
  F=qkv_gate_m256_tm
  I=F.create_tensor_map_tiled_from_view(x,(64,64),swizzle=F.TensorMapSwizzle.s128b,l2_promotion=F.TensorMapL2Promotion.l2_256b)
  self.kernel(I,w,y,ws,cnt).launch(use_pdl=True,grid=(128,1,1),block=(288,1,1),smem=self.SMEM,stream=stream)
 @cute.kernel
 def kernel(self,tx:cutlass.GridConstant[qkv_gate_m256_tm.TensorMap],w:cute.Tensor,y:cute.Tensor,ws:cute.Tensor,cnt:cute.Tensor):
  _H()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  V=self.ST
  t,_,_=cute.arch.thread_idx()
  b,_,_=cute.arch.block_idx()
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024)
  I=cute.recast_ptr(sm+8*V,dtype=cutlass.Uint64)
  Z=I+8
  r=b//64
  ae=b%64
  nt=ae//4
  mt=ae%4
  g=t//128
  ag=t%128
  if t==0:
   for s in cutlass.range_constexpr(8):
    cute.arch.mbarrier_init(I+s,1)
    cute.arch.mbarrier_init(Z+s,1)
   cute.arch.mbarrier_init_fence()
  cute.arch.sync_threads()
  if g==2:
   if ag==0:
    au=tx.get_ptr().toint()
    wb=w.iterator+(nt*128+r*64)*18432
    for s in cutlass.range(64,unroll=1):
     N=s%8
     if s>=8:
      _hM(Z+N,(s//8+1)%2)
     cute.arch.mbarrier_arrive_and_expect_tx(I+N,V)
     _j5(sm+N*V,au,(r*64+s)*64,mt*64,I+N)
     _qZ(sm+N*V+8192,wb+s*18432,I+N,18432)
  else:
   Y=g
   F=cute.make_rmem_tensor(cute.make_layout(72),cutlass.Float32)
   F.fill(0.0)
   d0=_dl(sm+Y*V)
   for j in cutlass.range(8,unroll=1):
    for u in cutlass.range_constexpr(4):
     _hM(I+Y+2*u,j%2)
     da=d0+u*2*V//16
     cute.nvgpu.warpgroup.fence()
     for q in cutlass.range_constexpr(4):
      v=_on(da+2*q,da+512+2*q,tuple(F[i]for i in range(72)))
      for i in cutlass.range_constexpr(72):
       F[i]=v[i]
     cute.nvgpu.warpgroup.commit_group()
     cute.nvgpu.warpgroup.wait_group(0)
     _g6(F,72)
     if ag==0:
      cute.arch.mbarrier_arrive(Z+Y+2*u)
   al=ag//32
   ak=ag%32
   Q=ag%64
   kp=(al//2)^r
   if Y!=kp:
    for q in cutlass.range_constexpr(18):
     _wh(_e0(sm+Y*V+q*1024+Q*16),*(F[4*q+e]for e in range(4)))
   cute.arch.barrier(barrier_id=1,number_of_threads=256)
   if Y==kp:
    for q in cutlass.range_constexpr(18):
     v=_wf(_e0(sm+(1-Y)*V+q*1024+Q*16))
     for e in cutlass.range_constexpr(4):
      F[4*q+e]=cute.math.add(F[4*q+e],v[e],ftz=True)
    aq=ws.iterator.toint()+((ae*2+(r^Y))*1152+Q)*16
    am=cnt.iterator.toint()+ae*4
    if Y==1:
     for q in cutlass.range_constexpr(18):
      _fU(aq+q*1024,*(F[4*q+e]for e in range(4)))
     cute.arch.barrier(barrier_id=2,number_of_threads=64)
     if Q==0:
      _lT(am)
    else:
     if Q==0:
      _vs(am)
     cute.arch.barrier(barrier_id=3,number_of_threads=64)
     for q in cutlass.range_constexpr(18):
      v=_eg(aq+q*1024)
      for e in cutlass.range_constexpr(4):
       F[4*q+e]=cute.math.add(F[4*q+e],v[e],ftz=True)
     ap=sm+2*V
     a=_e0(ap)+((al%2)*16+ak//4)*304+(ak%4)*4
     for q in cutlass.range_constexpr(18):
      _mw(a+q*16,F[4*q],F[4*q+1])
      _mw(a+8*304+q*16,F[4*q+2],F[4*q+3])
     cute.arch.barrier(barrier_id=3,number_of_threads=64)
     for i in cutlass.range_constexpr(9):
      rr=(Q+64*i)//18
      ch=(Q+64*i)%18
      _nu(ap+rr*304+ch*16,y.iterator+(mt*64+32*r+rr)*2304+nt*144+ch*8)
@qkv_gate_m128_dsl_user_op
def _wh(a,v0,v1,v2,v3,*,loc=None,ip=None):
 _P('st.shared.v4.f32 [$0], {$1, $2, $3, $4};','r,f,f,f,f,~{memory}',a,v0,v1,v2,v3,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _wf(a,*,loc=None,ip=None):
 return _P('ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];','=f,=f,=f,=f,r,~{memory}',a,res=(cutlass.Float32,)*4,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _fU(a,v0,v1,v2,v3,*,loc=None,ip=None):
 _P('st.global.cg.v4.f32 [$0], {$1, $2, $3, $4};','l,f,f,f,f,~{memory}',a,v0,v1,v2,v3,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _eg(a,*,loc=None,ip=None):
 return _P('ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];','=f,=f,=f,=f,l,~{memory}',a,res=(cutlass.Float32,)*4,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _lT(c,*,loc=None,ip=None):
 _P('fence.acq_rel.gpu; red.relaxed.gpu.global.add.s32 [$0], 1;','l,~{memory}',c,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _vs(c,*,loc=None,ip=None):
 _P('{ .reg .b32 t, v; .reg .pred p; atom.global.add.s32 t, [$0+2048], 1; shr.s32 t, t, 1; add.s32 t, t, 1; ''shl.b32 t, t, 1; W${:uid}: ld.acquire.gpu.global.b32 v, [$0]; setp.lt.s32 p, v, t; @p bra W${:uid}; }','l,~{memory}',c,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _mw(a,lo,hi,*,loc=None,ip=None):
 _P('{ .reg .b32 h; cvt.rn.bf16x2.f32 h, $2, $1; st.shared.b32 [$0], h; }','r,f,f,~{memory}',a,lo,hi,loc=loc,ip=ip)
def _wg(w):
 t=w.view(16,144,128,8,8).permute(0,2,1,3,4)
 r=torch.arange(144,device=w.device)[:,None]
 return t[:,:,r,torch.arange(8,device=w.device)^(r&7)].contiguous().view(-1).view(torch.uint8)
def _vi(weight,m=None,n=None,k=None):
 m,n,k=256 if m is None else int(m),2304 if n is None else int(n),8192 if k is None else int(k)
 if(m,n,k)!=(256,2304,8192)or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(n,k):
  raise ValueError('qkv_gate_m256: the BF16 qkv_gate matrix at m 256')
 F=weight.device
 I=(_wg(weight.contiguous()),torch.zeros(128*4608,dtype=torch.float32,device=F),torch.zeros(1024,dtype=torch.int32,device=F))
 cw,cws,ccnt=(from_dlpack(t,assumed_align=16)for t in I)
 N=torch.zeros((m,k),dtype=torch.bfloat16,device=F)
 O=torch.empty((m,n),dtype=torch.bfloat16,device=F)
 fn=cute.compile(_nX(),cw,from_dlpack(N,assumed_align=16),from_dlpack(O,assumed_align=16),cws,ccnt,_cM())
 def runner(x):
  y=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
  fn(cw,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),cws,ccnt,_cM())
  return y
 runner.held=I
 return runner
def _u2():
 cute.compile(_nX(),_R(cutlass.Uint8,(37748736,)),_R(cutlass.BFloat16,(256,8192)),_R(cutlass.BFloat16,(256,2304)),_R(cutlass.Float32,(589824,)),_R(cutlass.Int32,(1024,)),cuda.CUstream(0))
_bq,_b5=cutlass.Uint32,cutlass.Float32
_gO={"qkv_gate":(2304,8192,2,256,1),"o":(8192,1024,2,64,0),"pooler":(4096,8192,2,512,0),"unpooler":(1024,4096,2,128,9)}
def _X(ret,code,cons,*vals,loc=None,ip=None):
 return qkv_gate_m128_llvm.inline_asm(ret,[v.ir_value(loc=loc,ip=ip)for v in vals],code,cons,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _hd(ptr,n,*,loc=None,ip=None):
 F=','.join('$'+str(i)for i in range(n))
 N=_X(o_m008_ir.Type.parse('!llvm.struct<('+','.join(['i32']*n)+')>'),f'ld.global.nc.v{n}.u32 {{{F}}}, [${n}];','=r,'*n+'l',ptr.toint(loc=loc,ip=ip),loc=loc,ip=ip)
 return tuple(_bq(qkv_gate_m128_llvm.extractvalue(_bq.mlir_type,N,[i],loc=loc,ip=ip))for i in range(n))
@qkv_gate_m128_dsl_user_op
def _eZ(u,*,loc=None,ip=None):
 return _b5(qkv_gate_m128_llvm.bitcast(_b5.mlir_type,u.ir_value(loc=loc,ip=ip),loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _h5(a,b,sel,*,loc=None,ip=None):
 return _bq(_X(_bq.mlir_type,f'prmt.b32 $0, $1, $2, {sel};','=r,r,r',a,b,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _dk(op,*v,loc=None,ip=None):
 return _b5(_X(_b5.mlir_type,f'{op}.rn.f32 $0, '+', '.join('$'+str(i+1)for i in range(len(v)))+';',','.join(['=f']+['f']*len(v)),*v,loc=loc,ip=ip))
class _pW:
 def __init__(self,n,k,rows,nth,minb,comp):
  self.n,self.k,self.rows,self.nth,self.minb,self.comp=n,k,rows,nth,minb,comp
  self.bounds={'min_blocks_per_mp':minb}if minb else{}
  self.per,self.nwarp=k//(16*nth),nth//32
  self.pre=(n,k)!=(2304,8192)
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,tab:cute.Tensor,pmax:cutlass.Int32,base4:cutlass.Uint32,stream:cuda.CUstream):
  F=self.nth+(32 if self.comp else 0)
  self.kernel(wb,x,y,tab,pmax,base4).launch(use_pdl=True,grid=(self.n//self.rows,1,1),block=(F,1,1),max_number_threads=(F,1,1),stream=stream,**self.bounds)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,tab:cute.Tensor,pmax:cutlass.Int32,base4:cutlass.Uint32):
  _H()
  if cutlass.const_expr(not self.pre):
   cute.arch.griddepcontrol_wait()
   cute.arch.griddepcontrol_launch_dependents()
  F,_,_=cute.arch.thread_idx()
  I,_,_=cute.arch.block_idx()
  O=self.nwarp+(1 if self.comp else 0)
  N=utils.SmemAllocator().allocate_tensor(_b5,cute.make_layout((self.rows,O),stride=(O,1)))
  if F//32==self.nwarp:
   if cutlass.const_expr(self.comp):
    self.escapes(F%32,I,x,tab,pmax,base4,N)
  else:
   self.rows_dot(F,I,wb,x,base4,N)
  cute.arch.sync_threads()
  if F<self.rows:
   v=_b5(0.0)
   for q in cutlass.range_constexpr(O):
    v=_dk('add',v,N[F,q])
   y[0,I*self.rows+F]=v.to(cutlass.BFloat16)
 @cute.jit
 def escapes(self,lane,cta,x,tab,pmax,base4,red):
  if cutlass.const_expr(self.pre):
   cute.arch.griddepcontrol_wait()
   cute.arch.griddepcontrol_launch_dependents()
  tb=tab.iterator+cta*(pmax*2)
  Z,e1=_bq(0),_bq(0)
  if lane<pmax:
   Z,e1=_hd(tb+lane*2,2)
  N=cutlass.Int32(cute.arch.shuffle_sync(Z,0))
  Y=base4&0xFF
  Q=cute.make_rmem_tensor(cute.make_layout(self.rows),_b5)
  Q.fill(0.0)
  for i0 in range(0,N+1,32):
   i=i0+lane
   I,F=Z,e1
   if i0>0:
    I,F=_bq(0),_bq(0)
    if i<=N:
     I,F=_hd(tb+i*2,2)
   if(i>=1)&(i<=N):
    hi=(F>>8)&0xFF
    V=(hi&0x80)|(Y+7)
    if(hi&0x7F)<Y:
     V=(hi&0x80)|Y
    O=_dk('sub',_eZ(F<<16),_eZ(((V<<8)|(F&0xFF))<<16))
    c=_dk('mul',x[0,cutlass.Int32(I&0xFFFF)].to(_b5),O)
    rl=cutlass.Int32(I>>16)
    for r in cutlass.range_constexpr(self.rows):
     a=_b5(0.0)
     if rl==r:
      a=c
     Q[r]=_dk('add',Q[r],a)
  for r in cutlass.range_constexpr(self.rows):
   v=Q[r]
   for o in cutlass.range_constexpr(5):
    v=_dk('add',v,cute.arch.shuffle_sync_bfly(v,16>>o))
   if lane==0:
    red[r,self.nwarp]=v
 @cute.jit
 def rows_dot(self,tid,cta,wb,x,base4,red):
  F,ak,I,k=self.rows,self.nth,self.per,self.k
  Y=_hd
  if cutlass.const_expr(self.pre):
   Y=_lp
  lw,cw=[],[]
  for r in cutlass.range_constexpr(F):
   for j in cutlass.range_constexpr(I):
    e=(cta*F+r)*(k//2)+j*8*ak+8*tid
    if cutlass.const_expr(self.comp):
     lw.append(Y(wb.iterator+2*e,4))
     cw.append(Y(wb.iterator+(self.n*k+e),2))
    else:
     lw.append(Y(wb.iterator+4*e,4)+Y(wb.iterator+(4*e+16),4))
  if cutlass.const_expr(self.pre):
   cute.arch.griddepcontrol_wait()
   cute.arch.griddepcontrol_launch_dependents()
  xv=[]
  for j in cutlass.range_constexpr(I):
   xp=x.iterator+(j*16*ak+16*tid)
   xv.append(_hd(xp,4)+_hd(xp+8,4))
  N=_bq(0xFFFF0000)
  V=[_b5(0.0)]*F
  for j in cutlass.range_constexpr(I):
   xf=[]
   for e in cutlass.range_constexpr(8):
    xf+=[_eZ(xv[j][e]<<16),_eZ(xv[j][e]&N)]
   for r in cutlass.range_constexpr(F):
    if cutlass.const_expr(self.comp):
     O,c=lw[r*I+j],cw[r*I+j]
     p=[]
     for g in cutlass.range_constexpr(2):
      ha=((c[g]&0x07070707)+base4)|((c[g]<<4)&_bq(0x80808080))
      hb=(((c[g]>>4)&0x07070707)+base4)|(c[g]&_bq(0x80808080))
      p+=[_h5(O[2*g],ha,0x5140),_h5(O[2*g],ha,0x7362),_h5(O[2*g+1],hb,0x5140),_h5(O[2*g+1],hb,0x7362)]
    else:
     p=lw[r*I+j]
    v=V[r]
    for e in cutlass.range_constexpr(8):
     v=_dk('fma',_eZ(p[e]<<16),xf[2*e],v)
     v=_dk('fma',_eZ(p[e]&N),xf[2*e+1],v)
    V[r]=v
  al,am=tid%32,tid//32
  for r in cutlass.range_constexpr(F):
   v=V[r]
   for o in cutlass.range_constexpr(5):
    v=_dk('add',v,cute.arch.shuffle_sync_bfly(v,16>>o))
   if al==0:
    red[r,am]=v
def _mu(w,rows):
 n,k=w.shape
 N=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 hi=N>>8
 Y=hi&0x7F
 ap=torch.bincount(Y.flatten(),minlength=128)
 I=int(torch.stack([ap[b:b+8].sum()for b in range(121)]).argmax())
 o=(Y-I).clamp(0,7)
 am=(Y<I)|(Y>I+7)
 if int(am.sum())>n*k//200:
  return None
 Q,cc=am.nonzero(as_tuple=True)
 al=((((hi[Q,cc]>>7)<<7|(I+o[Q,cc]))<<8)|(N[Q,cc]&0xFF)).to(torch.int16).view(torch.bfloat16)
 Z=w[Q,cc].float()
 if not bool(((al.float()+(Z-al.float()))==Z).all()):
  return None
 V=Q//rows
 F=torch.bincount(V,minlength=n//rows)
 O=int(F.max())+1
 if O>_a2:
  return None
 aj=torch.arange(Q.numel(),device=w.device)-(torch.cumsum(F,0)-F)[V]+1
 ag=torch.zeros(n//rows*_a2*2,dtype=torch.int32,device=w.device)
 ak=ag[:n//rows*O*2].view(n//rows,O,2)
 ak[:,0,0]=F.to(torch.int32)
 ak[V,aj,0]=(((Q%rows)<<16)|cc).to(torch.int32)
 ak[V,aj,1]=N[Q,cc]
 g=(((hi>>7)<<3)|o).to(torch.uint8).view(n,k//8,8)
 ah=torch.cat([(N&0xFF).to(torch.uint8).view(-1),(g[:,:,:4]|(g[:,:,4:]<<4)).view(-1)])
 return ah,ag,O,I*0x01010101
def _hx(layer,weight,m,n,k,minb=None):
 n0,N,I,Y,V=_gO[layer]
 minb=V if minb is None else minb
 if(1 if m is None else m,n or n0,k or N)!=(1,n0,N)or weight.dtype!=torch.bfloat16:
  raise ValueError(f'{layer}: the BF16 matrix at m 1')
 w=weight[:n0,:N].contiguous()
 F=_mu(w,I)
 if F is None:
  F=(w.view(-1).view(torch.uint8),torch.zeros(n0//I*_a2*2,dtype=torch.int32,device=w.device),0,0)
 wb,Z,O,Q=F
 op=_pW(n0,N,I,Y,minb,O>0)
 cwb,ctab=from_dlpack(wb,assumed_align=16),from_dlpack(Z,assumed_align=16)
 x0,y0=(torch.empty((1,d),dtype=torch.bfloat16,device=w.device)for d in(N,n0))
 fn=_nt(op,cwb,from_dlpack(x0,assumed_align=16),from_dlpack(y0,assumed_align=16),ctab,_cM())
 pm,b4=cutlass.Int32(O),cutlass.Uint32(Q)
 def runner(x):
  y=torch.empty((1,n0),dtype=torch.bfloat16,device=x.device)
  fn(cwb,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),ctab,pm,b4,_cM())
  return y
 return runner
def _vd(weight,m=None,n=None,k=None):
 return _hx('qkv_gate',weight,m,n,k)
def _BN(weight,m=None,n=None,k=None):
 return _hx('o',weight,m,n,k)
def _wV(weight,m=None,n=None,k=None):
 return _hx('pooler',weight,m,n,k)
def _vj(weight,m=None,n=None,k=None):
 return _hx('unpooler',weight,m,n,k)
def _nt(op,wb,x,y,tab,stream):
 return cute.compile(op,wb,x,y,tab,cutlass.Int32(0),cutlass.Uint32(0),stream)
def _s0(layer,minb,comp):
 n,k,F,I,_=_gO[layer]
 _nt(_pW(n,k,F,I,minb,comp),_R(cutlass.Uint8,(n*k*(3 if comp else 4)//2,)),_R(cutlass.BFloat16,(1,k)),_R(cutlass.BFloat16,(1,n)),_R(cutlass.Int32,(n//F*_a2*2,)),cuda.CUstream(0))
class _x1:
 def __init__(self,m,n,k,ds=0,ncw=1):
  self.m,self.n,self.k,self.ds,self.ncw=m,n,k,ds,ncw
  self.S=k//32
  self.NC=self.S//_cN
  self.cb=4*_cN*768
  self.xb=m*128
  self.xc=_cN//2
  self.o_c=1024
  self.o_x=self.o_c+-(-m*_kD*8//1024)*1024
  self.o_w=self.o_x+(k//64)*self.xb
  self.smem=self.o_w+self.NC*self.cb
  self.rb=256+self.NC*self.cb
  assert m%8==0 and m<=32 and n%64==0 and k%(32*_cN)==0 and self.NC<=128
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,base4:cutlass.Uint32,stream:cuda.CUstream):
  I=_kC(self.m)
  F,N=pooler_m128_cpasync.make_tiled_tma_atom(pooler_m128_cpasync.CopyBulkTensorTileG2SOp(),x,I,(self.m,64))
  self.kernel(wb,F,N,I,y,base4).launch(use_pdl=True,grid=(self.n//64,1,1),block=(32*(4+self.ncw),1,1),smem=self.smem,stream=stream)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,atom:cute.CopyAtom,tx:cute.Tensor,sl:cute.ComposedLayout,y:cute.Tensor,base4:cutlass.Uint32):
  _H()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  al,_,_=cute.arch.thread_idx()
  b,_,_=cute.arch.block_idx()
  F,I=al%32,al//32
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024)
  O=_e0(sm)
  Y=cute.recast_ptr(sm,dtype=cutlass.Uint64)
  CH,NC,CS=_cN,self.NC,_kD
  if al==0:
   for i in cutlass.range_constexpr(NC):
    cute.arch.mbarrier_init(Y+i,1)
   cute.arch.mbarrier_init_fence()
  cute.arch.sync_threads()
  if al==0:
   aJ=_cj(atom,Y)
   for i in cutlass.range_constexpr(NC):
    cute.arch.mbarrier_arrive_and_expect_tx(Y+i,self.cb+self.xc*self.xb)
    for j in cutlass.range_constexpr(self.xc):
     _j5(sm+self.o_x+(self.xc*i+j)*self.xb,aJ,(self.xc*i+j)*64,0,Y+i)
    _qZ(sm+self.o_w+i*self.cb,wb.iterator+b*self.rb+256+i*self.cb,Y+i,self.cb)
  V=cute.make_rmem_tensor(cute.make_layout(self.m//2),_du)
  V.fill(0.0)
  if I>=4:
   if cutlass.const_expr(self.ncw==1):
    e0,e1=_or(wb.iterator.toint()+_jt(b*self.rb+F*8))
    for q in cutlass.range_constexpr(-(-self.m*CS//64)):
     if q*32+F<self.m*CS//2:
      _p7(O+self.o_c+(q*32+F)*16)
    az=_c1(_os(((e0>>31)!=0).to(_c1)))
    xr=O+self.o_x+(F//8)*1024+(F%8)*128
    for e in cutlass.range(0,az,unroll=1):
     p=_a6(cute.arch.shuffle_sync(e0,e))
     tv=_a6(cute.arch.shuffle_sync(e1,e))
     st,ln,iv=(p>>16)&31,(p>>4)&31,p&15
     _nw(O+(st//CH)*8)
     kk=st*32+((iv>>2)&1)*16+((iv>>1)&1)*8+(ln&3)*2+(iv&1)
     ak=((p>>24)&3)*16+(ln>>2)+(iv>>3)*8
     wt=_eF((_du,),'mov.b32 $0, $1;','=f,r',tv<<16)
     wd=_eF((_du,),'mov.b32 $0, $1;','=f,r',tv&0xFFFF0000)
     if F<self.m:
      xv=_p6(xr+(kk>>6)*self.xb+((((kk>>3)&7)^(F%8))<<4)+(kk&7)*2)
      ca=O+self.o_c+(F*CS+ak)*8
      ct,cd=_g7(ca)
      _ot(ca,ct+wt*xv,cd+wd*xv)
   else:
    cw=I-4
    e0,e1=_or(wb.iterator.toint()+_jt(b*self.rb+F*8))
    for q in cutlass.range_constexpr(-(-self.m*CS//64)):
     z=q*32+F
     if(z<self.m*CS//2)&(((z%(CS//2))%self.ncw)==cw):
      _p7(O+self.o_c+z*16)
    az=_c1(_os(((e0>>31)!=0).to(_c1)))
    rl=((e0>>24)&3)*16+(((e0>>4)&31)>>2)+((e0&15)>>3)*8
    aM=(F<az)&((((rl>>1)%self.ncw))==cw)
    N=_CF(aM.to(_c1))
    xr=O+self.o_x+(F//8)*1024+(F%8)*128
    while N!=0:
     e=_DO((N&(_a6(0)-N))-1)
     N=N&(N-1)
     p=_a6(cute.arch.shuffle_sync(e0,e))
     tv=_a6(cute.arch.shuffle_sync(e1,e))
     st,ln,iv=(p>>16)&31,(p>>4)&31,p&15
     _nw(O+(st//CH)*8)
     kk=st*32+((iv>>2)&1)*16+((iv>>1)&1)*8+(ln&3)*2+(iv&1)
     ak=((p>>24)&3)*16+(ln>>2)+(iv>>3)*8
     wt=_eF((_du,),'mov.b32 $0, $1;','=f,r',tv<<16)
     wd=_eF((_du,),'mov.b32 $0, $1;','=f,r',tv&0xFFFF0000)
     if F<self.m:
      xv=_p6(xr+(kk>>6)*self.xb+((((kk>>3)&7)^(F%8))<<4)+(kk&7)*2)
      ca=O+self.o_c+(F*CS+ak)*8
      ct,cd=_g7(ca)
      _ot(ca,ct+wt*xv,cd+wd*xv)
  else:
   sw=O+self.o_w+I*(CH*768)
   cute.nvgpu.warpgroup.fence()
   for i in cutlass.range_constexpr(NC):
    _hM(Y+i,0)
    dd=[]
    for c in cutlass.range_constexpr(CH):
     ub=sw+i*self.cb+c*768
     dd+=_rV(_tB(ub+F*16)+_tA(ub+512+F*8),base4)
    cute.nvgpu.warpgroup.fence()
    for c in cutlass.range_constexpr(CH):
     s=i*CH+c
     d=dd[8*c:8*c+8]
     for h in cutlass.range_constexpr(2):
      db=_dl(sm+self.o_x+(s//2)*self.xb)+2*(2*(s%2)+h)
      v=_p8([d[2*h],d[4+2*h],d[2*h+1],d[5+2*h]],db,tuple(V[q]for q in range(self.m//2)))
      for q in cutlass.range_constexpr(self.m//2):
       V[q]=v[q]
    cute.nvgpu.warpgroup.commit_group()
    cute.nvgpu.warpgroup.wait_group(1)
   cute.nvgpu.warpgroup.wait_group(0)
   _g6(V,self.m//2)
  cute.arch.sync_threads()
  if cutlass.const_expr(self.ds):
   if I<4:
    Z=((F>>2)&1).to(_c1)
    for j in cutlass.range_constexpr(self.m//8):
     for h in cutlass.range_constexpr(2):
      v=[]
      for q in(2*h,2*h+1):
       Q=8*j+2*(F%4)+q%2
       ct,cd=_g7(O+self.o_c+(Q*CS+16*I+F//4+8*h)*8)
       v.append((V[4*j+q]-cd)+ct)
      aA=cutlass.select_(Z==1,v[1],v[0])
      aL=cutlass.select_(Z==1,v[0],v[1])
      aH=cute.arch.shuffle_sync_bfly(aL,4)
      lo=cutlass.select_(Z==1,aH,aA)
      hi=cutlass.select_(Z==1,aA,aH)
      Q=8*j+2*(F%4)+Z
      ak=b*64+16*I+8*h+(F//4)-Z
      _uD(y.iterator.toint()+cutlass.Int64((Q*self.n+ak)*2),lo,hi)
  else:
   aZ=cute.make_tensor(cute.recast_ptr(sm+self.o_x,dtype=cutlass.BFloat16),cute.make_layout(self.m*72))
   if I<4:
    cv=[]
    for j in cutlass.range_constexpr(self.m//8):
     for q in cutlass.range_constexpr(4):
      Q=8*j+2*(F%4)+q%2
      cv.append(_g7(O+self.o_c+(Q*CS+16*I+F//4+8*(q//2))*8))
    for j in cutlass.range_constexpr(self.m//8):
     for q in cutlass.range_constexpr(4):
      Q=8*j+2*(F%4)+q%2
      ct,cd=cv[4*j+q]
      aZ[Q*72+16*I+F//4+8*(q//2)]=((V[4*j+q]-cd)+ct).to(cutlass.BFloat16)
   cute.arch.sync_threads()
   for z in range(al,self.m*8,32*(4+self.ncw)):
    t=z//8
    ch=z%8
    _nu(sm+self.o_x+t*144+ch*16,y.iterator+t*self.n+b*64+ch*8)
_tW,_sJ=0,4
@qkv_gate_m128_dsl_user_op
def _CF(p,*,loc=None,ip=None):
 return _P('{ .reg .pred q; setp.ne.b32 q, $1, 0; vote.sync.ballot.b32 $0, q, 0xffffffff; }','=r,r',_c1(p),res=(_a6,),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _DO(v,*,loc=None,ip=None):
 return _P('popc.b32 $0, $1;','=r,r',_a6(v),res=(_c1,),loc=loc,ip=ip)
def _Do(weight,m=None,n=None,k=None,ds=None,ncw=None):
 m,n,k=32 if m is None else int(m),8192 if n is None else int(n),1024 if k is None else int(k)
 if n!=8192 or k!=1024 or m not in(16,32)or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(n,k):
  return None
 p=_p5(weight.contiguous())
 if p is None:
  return None
 I,F=p
 fn=cute.compile(_x1(m,n,k,_tW if ds is None else ds,_sJ if ncw is None else ncw),*_kE(m,n,k))
 cwb,b4=from_dlpack(I,assumed_align=16),cutlass.Uint32(F)
 def runner(x):
  y=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
  fn(cwb,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),b4,_cM())
  return y
 runner.keep=I
 return runner
def _o32y_compile_all():
 for I,F in _rS:
  cute.compile(_x1(32,8192,1024,I,F),*_kE(32,8192,1024))
_rS=((_tW,_sJ),)
_i4,_ma=4096,8192
_l=32
_F,_f3=cutlass.Uint32,cutlass.Float32
def _p(n,t='i32'):
 return o_m008_ir.Type.parse('!llvm.struct<('+','.join([t]*n)+')>')
def _q(st,n,typ,loc=None,ip=None):
 return[typ(qkv_gate_m128_llvm.extractvalue(typ.mlir_type,st,[i],loc=loc,ip=ip))for i in range(n)]
@qkv_gate_m128_dsl_user_op
def _y7(addr,pol,*,loc=None,ip=None):
 a=cutlass.Int64(addr).ir_value(loc=loc,ip=ip)
 if pol is None:
  F,I,N='ld.global.nc.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',[a]
 elif isinstance(pol,str):
  F=('{ .reg .b64 q; createpolicy.fractional.L2::evict_first.b64 q, 1.0; ''ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], q; }')
  I,N='=r,=r,=r,=r,l',[a]
 else:
  F='ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], $5;'
  I,N='=r,=r,=r,=r,l,l',[a,cutlass.Uint64(pol).ir_value(loc=loc,ip=ip)]
 Q=qkv_gate_m128_llvm.inline_asm(_p(4),N,F,I,has_side_effects=True,loc=loc,ip=ip)
 return _q(Q,4,_F,loc,ip)
@qkv_gate_m128_dsl_user_op
def _y8(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_F,loc,ip)
@qkv_gate_m128_dsl_user_op
def _y6(addr,*,loc=None,ip=None):
 return _F(qkv_gate_m128_llvm.inline_asm(_F.mlir_type,[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.u32 $0, [$1];','=r,l',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _iW(*,loc=None,ip=None):
 return cutlass.Uint64(qkv_gate_m128_llvm.inline_asm(cutlass.Uint64.mlir_type,[],'createpolicy.fractional.L2::evict_first.b64 $0, 1.0;','=l',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _c2(addr,nbytes,*,loc=None,ip=None):
 _P('cp.async.bulk.prefetch.L2.global [$0], $1;','l,r,~{memory}',cutlass.Int64(addr),cutlass.Int32(nbytes),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _f4(key,*,loc=None,ip=None):
 _P('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; ''trap; Z${:uid}: }','r,~{memory}',_F(key),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _xd(a,*,loc=None,ip=None):
 return _F(_X(_F.mlir_type,'shf.l.wrap.b32 $0, $1, $1, 4;','=r,r',a,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _hB(a,b,sel,*,loc=None,ip=None):
 return _F(_X(_F.mlir_type,f'prmt.b32 $0, $1, $2, {sel};','=r,r,r',a,b,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _y9(c,a,b0,b1,*,loc=None,ip=None):
 F=_X(_p(4,'f32'),'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, ''{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',*a,b0,b1,*c,loc=loc,ip=ip)
 return _q(F,4,_f3,loc,ip)
@qkv_gate_m128_dsl_user_op
def _x6(addr,v,*,loc=None,ip=None):
 _P('st.shared.v4.f32 [$0], {$1,$2,$3,$4};','r,f,f,f,f,~{memory}',_F(addr),*v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _p9(addr,*,loc=None,ip=None):
 return _f3(qkv_gate_m128_llvm.inline_asm(_f3.mlir_type,[_F(addr).ir_value(loc=loc,ip=ip)],'ld.shared.f32 $0, [$1];','=f,r',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _c3(addr,v,*,loc=None,ip=None):
 _P('{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }','l,f,~{memory}',cutlass.Int64(addr),v,loc=loc,ip=ip)
def _ca(u):
 s=['{','.reg .pred p, h;','.reg .b32 t, rg, xr, me;','mov.b32 me, $18;','L${:uid}:','shr.u32 t, $17, 26;',f'setp.ne.u32 p, t, {u};','@p bra D${:uid};','bfe.u32 t, $17, 21, 5;','mov.u32 rg, %laneid;','setp.eq.u32 p, t, rg;','bfe.u32 rg, $17, 17, 4;','and.b32 xr, $17, 127;','shl.b32 xr, xr, 8;','and.b32 t, $17, 65536;','setp.ne.u32 h, t, 0;','@h shl.b32 xr, xr, 16;','selp.b32 xr, xr, 0, p;']
 for r in range(16):
  s+=[f'setp.eq.u32 p, rg, {r};',f'@p xor.b32 ${r}, ${r}, xr;']
 s+=['add.u32 $16, $16, 1;','setp.lt.u32 p, $16, 32;','shfl.sync.idx.b32 $17, me, $16, 31, -1;','@!p mov.b32 $17, -1;','bra L${:uid};','D${:uid}:','}']
 return'\n'.join(s)
@qkv_gate_m128_dsl_user_op
def _xc(a,ep,nxt,my_e,u,*,loc=None,ip=None):
 I=qkv_gate_m128_llvm.inline_asm(_p(18),[v.ir_value(loc=loc,ip=ip)for v in(my_e,*a,ep,nxt)],_ca(u),','.join(['=r']*18+['r']+[str(i)for i in range(18)]),has_side_effects=True,loc=loc,ip=ip)
 v=_q(I,18,_F,loc,ip)
 return v[:16],v[16],v[17]
class _hA:
 def __init__(self,cfg,rp=0):
  self.mt,self.wr,self.wk,self.st,self.minb,self.ev,self.pf,self.xa,self.cut=cfg[:9]
  self.n,self.k=cfg[9:11]if len(cfg)>9 else(_i4,_ma)
  self.nw=self.wr*self.wk
  self.nt=32*self.nw
  self.ku=self.k//(64*self.wk)
  self.ctas=self.n//(16*self.wr)
  assert self.n%(16*self.wr)==0 and self.k%(64*self.wk)==0 and self.ku<63
  self.g=self.ctas*self.nw
  self.ni=self.wr*self.mt*32
  self.smem=self.wk*self.ni*16
  self.rp=rp
  self.rstep=-1
  if rp:
   _Cn(self)
 def xfrags(self,xbase,s):
  return[_y8(xbase+(n*8*self.k+s*64)*2+h*16)for n in range(self.mt)for h in range(2)]
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32,stream:cuda.CUstream):
  F={'min_blocks_per_mp':self.minb}if self.minb else{}
  self.kernel(wb,x,y,esc,base4,wb,esc,x,x,x,y,esc,base4).launch(use_pdl=True,grid=(self.ctas,1,1),block=(self.nt,1,1),max_number_threads=(self.nt,1,1),smem=self.smem,stream=stream,**F)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32,rw:cute.Tensor,resc:cute.Tensor,sx:cute.Tensor,rs:cute.Tensor,wn:cute.Tensor,part:cute.Tensor,rc:cute.Tensor,e0x2:cutlass.Uint32):
  _H()
  if cutlass.const_expr(self.rp):
   rt,_,_=cute.arch.thread_idx()
   if rt==0:
    _C8(self,rw,resc,wn)
   cute.arch.sync_threads()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  O,_,_=cute.arch.thread_idx()
  N,_,_=cute.arch.block_idx()
  I=O>>5
  F=O&31
  aF=I%self.wr
  if cutlass.const_expr(self.rp):
   if O==0:
    _DV(self,sx,rs,N)
  an=I//self.wr
  gw=N*self.nw+I
  ustep=self.g*1536
  wbase=wb.iterator.toint()+cutlass.Int64(gw*1536+F*16)
  xbase=x.iterator.toint()+cutlass.Int64(((F>>2)*self.k+an*(self.ku*64)+(F&3)*16)*2)
  pol=_iW()if cutlass.const_expr(self.ev==1)else('inline'if cutlass.const_expr(self.ev==2)else None)
  if cutlass.const_expr(self.pf>0):
   if O==0:
    aj=wb.iterator.toint()+cutlass.Int64(N*(self.nw*1536))
    for ps in cutlass.range_constexpr(self.st,min(self.ku,self.st+self.pf)):
     _c2(aj+ps*ustep,self.nw*1536)
  ae=_y6(esc.iterator.toint()+cutlass.Int64((gw*32+F)*4))
  W,X={},{}
  def load_w(s):
   W[s]=[_y7(wbase+s*ustep+l*512,pol)for l in range(3)]
  def load_x(s):
   X[s]=self.xfrags(xbase,s)
  for s in cutlass.range_constexpr(self.st):
   if cutlass.const_expr(self.xa):
    load_x(s)
   load_w(s)
   if cutlass.const_expr(self.cut):
    _f4(base4)
  Y=[_f3(0.0)]*(4*self.mt)
  ep=_F(0)
  am=_F(cute.arch.shuffle_sync(ae,0))
  for s in cutlass.range_constexpr(self.ku):
   lw,cw=W[s][0]+W[s][1],W[s][2]
   a=[]
   for q in cutlass.range_constexpr(4):
    h0=(cw[q]&_F(0x87878787))+base4
    h1=(_xd(cw[q])&_F(0x87878787))+base4
    a+=[_hB(lw[2*q],h0,0x5140),_hB(lw[2*q],h0,0x7362),_hB(lw[2*q+1],h1,0x5140),_hB(lw[2*q+1],h1,0x7362)]
   if cutlass.const_expr(not self.xa):
    load_x(s)
   if cutlass.const_expr(s+self.st<self.ku):
    if cutlass.const_expr(self.xa):
     load_x(s+self.st)
    load_w(s+self.st)
    if cutlass.const_expr(self.cut):
     _f4(base4)
    if cutlass.const_expr(self.pf>0):
     if O==0:
      if cutlass.const_expr(s+self.st+self.pf<self.ku):
       _c2(wb.iterator.toint()+cutlass.Int64(N*(self.nw*1536))+(s+self.st+self.pf)*ustep,self.nw*1536)
   a,ep,am=_xc(a,ep,am,ae,s)
   xs=X[s]
   for n in cutlass.range_constexpr(self.mt):
    b=xs[2*n]+xs[2*n+1]
    c=Y[4*n:4*n+4]
    for q in cutlass.range_constexpr(4):
     c=_y9(c,a[4*q:4*q+4],b[2*q],b[2*q+1])
    Y[4*n:4*n+4]=c
   if cutlass.const_expr(s==self.rstep):
    _f4(base4)
    if I<16:
     _Co(self,I,F,e0x2)
     cute.arch.barrier(barrier_id=1,number_of_threads=512)
     if I==0:
      _C7(self,part,rc,N,F)
    _f4(base4)
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16)
  sb=_F(sm.toint())
  for n in cutlass.range_constexpr(self.mt):
   _x6(sb+_F((an*self.ni+(aF*self.mt+n)*32+F)*16),Y[4*n:4*n+4])
  cute.arch.sync_threads()
  for i0 in cutlass.range_constexpr(0,self.ni*4,self.nt):
   i=O+i0
   if i<self.ni*4:
    v=_p9(sb+_F(i*4))
    for p in cutlass.range_constexpr(1,self.wk):
     v=v+_p9(sb+_F((p*self.ni*4+i)*4))
    V,al=i>>2,i&3
    Z,Q=V&31,V>>5
    ax,ap=Q%self.mt,Q//self.mt
    aD=(N*self.wr+ap)*16+(Z>>2)+8*(al>>1)
    aE=ax*8+2*(Z&3)+(al&1)
    _c3(y.iterator.toint()+cutlass.Int64((aE*self.n+aD)*2),v)
def _x5(w,cfg):
 F=_hA(cfg)
 n,k=F.n,F.k
 assert tuple(w.shape)==(n,k)
 aq=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 v=aq.view(n//16,2,8,k//64,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(n//16,k//64,32,32)
 ah=(v>>8)&127
 aw=torch.bincount(ah.flatten(),minlength=128)
 V=int(torch.stack([aw[b:b+8].sum()for b in range(121)]).argmax())
 d=ah-V
 Z=(d>=0)&(d<8)
 f=(torch.where(Z,d,torch.zeros_like(d))|(((v>>15)&1)<<7)).long().view(n//16,k//64,32,4,2,4)
 sh=torch.arange(4,device=w.device).long()*8
 aD,ap=(f[...,0,:]<<sh).sum(-1),(f[...,1,:]<<sh).sum(-1)
 O=(aD|(((ap>>4)|(ap<<28))&0xFFFFFFFF)).to(torch.int64)
 O=torch.where(O>=2**31,O-2**32,O).to(torch.int32).contiguous().view(torch.uint8)
 lo=(v&255).to(torch.uint8)
 an=torch.stack([lo[...,:16],lo[...,16:],O.view(n//16,k//64,32,16)],dim=2).reshape(n//16,k//64,1536)
 aE=torch.arange(F.ku,device=w.device).view(F.ku,1)
 gw=torch.arange(F.g,device=w.device).view(1,F.g)
 aA,ak=gw//F.nw,gw%F.nw
 rt=aA*F.wr+ak%F.wr
 ch=(ak//F.wr)*F.ku+aE
 aj=an[rt.expand(F.ku,F.g).reshape(-1),ch.reshape(-1)].contiguous().view(-1)
 Q=torch.full((F.g,_l),-1,dtype=torch.int64,device=w.device)
 er,ec,el,ev=(~Z).nonzero().unbind(1)
 if er.numel():
  I=(er//F.wr)*F.nw+(ec//F.ku)*F.wr+er%F.wr
  Y=ec%F.ku
  N=torch.argsort(I*64+Y)
  I,Y,el,ev,x7=I[N],Y[N],el[N],ev[N],(ah[er,ec,el,ev]^V)[N]
  ae=torch.bincount(I,minlength=F.g)
  if int(ae.max())>_l:
   return None
  ax=torch.arange(I.numel(),device=w.device)-(torch.cumsum(ae,0)-ae)[I]
  Q[I,ax]=Y<<26|el<<21|(ev>>1)<<17|(ev&1)<<16|x7
 Q=torch.where(Q>=2**31,Q-2**32,Q).to(torch.int32).view(-1).contiguous()
 return aj,Q,V*0x01010101
def _dc(op):
 return cute.compile(op,_R(cutlass.Uint8,(op.n*op.k*3//2,)),_R(cutlass.BFloat16,(op.mt*8,op.k)),_R(cutlass.BFloat16,(op.mt*8,op.n)),_R(cutlass.Int32,(op.g*_l,)),cutlass.Uint32(0),cuda.CUstream(0),options=_iV)
def _xa(weight,m,cfg,cls=None):
 op=(cls or _hA)(cfg)
 if m!=op.mt*8 or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(op.n,op.k):
  return None
 F=_x5(weight,cfg)
 if F is None:
  return None
 I,O,N=F
 fn=_dc(op)
 cs,ce,b4=from_dlpack(I,assumed_align=16),from_dlpack(O,assumed_align=16),cutlass.Uint32(N)
 def runner(x):
  y=torch.empty((m,op.n),dtype=torch.bfloat16,device=x.device)
  fn(cs,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),ce,b4,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.held=(I,O,N)
 return runner
_h9=(1,2,16,1,1,0,0,0,0)
def _xb(weight,m=None,n=None,k=None):
 if(m,n,k)!=(8,_i4,_ma):
  return None
 return _xa(weight,8,_h9)
def _pooler_m008_compile_all():
 _dc(_hA(_h9))
_mc,_mb=4096,8192
_aA,_f5=cutlass.Uint32,cutlass.Float32
@qkv_gate_m128_dsl_user_op
def _za(addr,pol,*,loc=None,ip=None):
 a=cutlass.Int64(addr).ir_value(loc=loc,ip=ip)
 if pol is None:
  F,I,N='ld.global.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',[a]
 elif isinstance(pol,str):
  F=('{ .reg .b64 q; createpolicy.fractional.L2::evict_first.b64 q, 1.0; ''ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], q; }')
  I,N='=r,=r,=r,=r,l',[a]
 else:
  F='ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], $5;'
  I,N='=r,=r,=r,=r,l,l',[a,cutlass.Uint64(pol).ir_value(loc=loc,ip=ip)]
 Q=qkv_gate_m128_llvm.inline_asm(_p(4),N,F,I,has_side_effects=True,loc=loc,ip=ip)
 return _q(Q,4,_aA,loc,ip)
@qkv_gate_m128_dsl_user_op
def _zb(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_aA,loc,ip)
@qkv_gate_m128_dsl_user_op
def _y_(addr,*,loc=None,ip=None):
 return _aA(qkv_gate_m128_llvm.inline_asm(_aA.mlir_type,[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.u32 $0, [$1];','=r,l',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _p_(key,*,loc=None,ip=None):
 _P('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; ''trap; Z${:uid}: }','r,~{memory}',_aA(key),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _xh(a,*,loc=None,ip=None):
 return _aA(_X(_aA.mlir_type,'shf.l.wrap.b32 $0, $1, $1, 4;','=r,r',a,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _hC(a,b,sel,*,loc=None,ip=None):
 return _aA(_X(_aA.mlir_type,f'prmt.b32 $0, $1, $2, {sel};','=r,r,r',a,b,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _zc(c,a,b0,b1,*,loc=None,ip=None):
 F=_X(_p(4,'f32'),'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, ''{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',*a,b0,b1,*c,loc=loc,ip=ip)
 return _q(F,4,_f5,loc,ip)
@qkv_gate_m128_dsl_user_op
def _x8(addr,v,*,loc=None,ip=None):
 _P('st.shared.v4.f32 [$0], {$1,$2,$3,$4};','r,f,f,f,f,~{memory}',_aA(addr),*v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _qa(addr,*,loc=None,ip=None):
 return _f5(qkv_gate_m128_llvm.inline_asm(_f5.mlir_type,[_aA(addr).ir_value(loc=loc,ip=ip)],'ld.shared.f32 $0, [$1];','=f,r',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _xg(a,ep,nxt,my_e,u,*,loc=None,ip=None):
 I=qkv_gate_m128_llvm.inline_asm(_p(18),[v.ir_value(loc=loc,ip=ip)for v in(my_e,*a,ep,nxt)],_ca(u),','.join(['=r']*18+['r']+[str(i)for i in range(18)]),has_side_effects=True,loc=loc,ip=ip)
 v=_q(I,18,_aA,loc,ip)
 return v[:16],v[16],v[17]
class _j8:
 def __init__(self,cfg):
  self.mt,self.wr,self.wk,self.st,self.minb,self.ev,self.pf,self.xa,self.cut=cfg[:9]
  self.n,self.k=cfg[9:11]if len(cfg)>9 else(_mc,_mb)
  self.nw=self.wr*self.wk
  self.nt=32*self.nw
  self.ku=self.k//(64*self.wk)
  self.ctas=self.n//(16*self.wr)
  assert self.n%(16*self.wr)==0 and self.k%(64*self.wk)==0 and self.ku<63
  self.g=self.ctas*self.nw
  self.ni=self.wr*self.mt*32
  self.smem=self.wk*self.ni*16
 def xfrags(self,xbase,s):
  return[_zb(xbase+(n*8*self.k+s*64)*2+h*16)for n in range(self.mt)for h in range(2)]
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32,stream:cuda.CUstream):
  F={'min_blocks_per_mp':self.minb}if self.minb else{}
  self.kernel(wb,x,y,esc,base4).launch(use_pdl=True,grid=(self.ctas,1,1),block=(self.nt,1,1),max_number_threads=(self.nt,1,1),smem=self.smem,stream=stream,**F)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32):
  _H()
  O,_,_=cute.arch.thread_idx()
  V,_,_=cute.arch.block_idx()
  Q=O>>5
  F=O&31
  aE=Q%self.wr
  an=Q//self.wr
  gw=V*self.nw+Q
  ustep=self.g*1536
  wbase=wb.iterator.toint()+cutlass.Int64(gw*1536+F*16)
  xbase=x.iterator.toint()+cutlass.Int64(((F>>2)*self.k+an*(self.ku*64)+(F&3)*16)*2)
  pol=_iW()if cutlass.const_expr(self.ev==1)else('inline'if cutlass.const_expr(self.ev==2)else None)
  if cutlass.const_expr(self.pf>0):
   if O==0:
    aj=wb.iterator.toint()+cutlass.Int64(V*(self.nw*1536))
    for ps in cutlass.range_constexpr(self.st,min(self.ku,self.st+self.pf)):
     _c2(aj+ps*ustep,self.nw*1536)
  ae=_y_(esc.iterator.toint()+cutlass.Int64((gw*32+F)*4))
  W,X={},{}
  def load_w(s):
   W[s]=[_za(wbase+s*ustep+l*512,pol)for l in range(3)]
  def load_x(s):
   X[s]=self.xfrags(xbase,s)
  for s in cutlass.range_constexpr(self.st):
   load_w(s)
   if cutlass.const_expr(self.cut):
    _p_(base4)
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  if cutlass.const_expr(self.xa):
   for s in cutlass.range_constexpr(self.st):
    load_x(s)
  Y=[_f5(0.0)]*(4*self.mt)
  ep=_aA(0)
  am=_aA(cute.arch.shuffle_sync(ae,0))
  for s in cutlass.range_constexpr(self.ku):
   lw,cw=W[s][0]+W[s][1],W[s][2]
   a=[]
   for q in cutlass.range_constexpr(4):
    h0=(cw[q]&_aA(0x87878787))+base4
    h1=(_xh(cw[q])&_aA(0x87878787))+base4
    a+=[_hC(lw[2*q],h0,0x5140),_hC(lw[2*q],h0,0x7362),_hC(lw[2*q+1],h1,0x5140),_hC(lw[2*q+1],h1,0x7362)]
   if cutlass.const_expr(not self.xa):
    load_x(s)
   if cutlass.const_expr(s+self.st<self.ku):
    if cutlass.const_expr(self.xa):
     load_x(s+self.st)
    load_w(s+self.st)
    if cutlass.const_expr(self.cut):
     _p_(base4)
    if cutlass.const_expr(self.pf>0):
     if O==0:
      if cutlass.const_expr(s+self.st+self.pf<self.ku):
       _c2(wb.iterator.toint()+cutlass.Int64(V*(self.nw*1536))+(s+self.st+self.pf)*ustep,self.nw*1536)
   a,ep,am=_xg(a,ep,am,ae,s)
   xs=X[s]
   for n in cutlass.range_constexpr(self.mt):
    b=xs[2*n]+xs[2*n+1]
    c=Y[4*n:4*n+4]
    for q in cutlass.range_constexpr(4):
     c=_zc(c,a[4*q:4*q+4],b[2*q],b[2*q+1])
    Y[4*n:4*n+4]=c
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16)
  sb=_aA(sm.toint())
  for n in cutlass.range_constexpr(self.mt):
   _x8(sb+_aA((an*self.ni+(aE*self.mt+n)*32+F)*16),Y[4*n:4*n+4])
  cute.arch.sync_threads()
  for i0 in cutlass.range_constexpr(0,self.ni*4,self.nt):
   i=O+i0
   if i<self.ni*4:
    v=_qa(sb+_aA(i*4))
    for p in cutlass.range_constexpr(1,self.wk):
     v=v+_qa(sb+_aA((p*self.ni*4+i)*4))
    N,al=i>>2,i&3
    Z,I=N&31,N>>5
    aw,ap=I%self.mt,I//self.mt
    aC=(V*self.wr+ap)*16+(Z>>2)+8*(al>>1)
    aD=aw*8+2*(Z&3)+(al&1)
    _c3(y.iterator.toint()+cutlass.Int64((aD*self.n+aC)*2),v)
def _x7(w,cfg):
 F=_j8(cfg)
 n,k=F.n,F.k
 assert tuple(w.shape)==(n,k)
 aq=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 v=aq.view(n//16,2,8,k//64,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(n//16,k//64,32,32)
 ah=(v>>8)&127
 aw=torch.bincount(ah.flatten(),minlength=128)
 V=int(torch.stack([aw[b:b+8].sum()for b in range(121)]).argmax())
 d=ah-V
 Z=(d>=0)&(d<8)
 f=(torch.where(Z,d,torch.zeros_like(d))|(((v>>15)&1)<<7)).long().view(n//16,k//64,32,4,2,4)
 sh=torch.arange(4,device=w.device).long()*8
 aD,ap=(f[...,0,:]<<sh).sum(-1),(f[...,1,:]<<sh).sum(-1)
 O=(aD|(((ap>>4)|(ap<<28))&0xFFFFFFFF)).to(torch.int64)
 O=torch.where(O>=2**31,O-2**32,O).to(torch.int32).contiguous().view(torch.uint8)
 lo=(v&255).to(torch.uint8)
 an=torch.stack([lo[...,:16],lo[...,16:],O.view(n//16,k//64,32,16)],dim=2).reshape(n//16,k//64,1536)
 aE=torch.arange(F.ku,device=w.device).view(F.ku,1)
 gw=torch.arange(F.g,device=w.device).view(1,F.g)
 aA,ak=gw//F.nw,gw%F.nw
 rt=aA*F.wr+ak%F.wr
 ch=(ak//F.wr)*F.ku+aE
 aj=an[rt.expand(F.ku,F.g).reshape(-1),ch.reshape(-1)].contiguous().view(-1)
 Q=torch.full((F.g,_l),-1,dtype=torch.int64,device=w.device)
 er,ec,el,ev=(~Z).nonzero().unbind(1)
 if er.numel():
  I=(er//F.wr)*F.nw+(ec//F.ku)*F.wr+er%F.wr
  Y=ec%F.ku
  N=torch.argsort(I*64+Y)
  I,Y,el,ev,x7=I[N],Y[N],el[N],ev[N],(ah[er,ec,el,ev]^V)[N]
  ae=torch.bincount(I,minlength=F.g)
  if int(ae.max())>_l:
   return None
  ax=torch.arange(I.numel(),device=w.device)-(torch.cumsum(ae,0)-ae)[I]
  Q[I,ax]=Y<<26|el<<21|(ev>>1)<<17|(ev&1)<<16|x7
 Q=torch.where(Q>=2**31,Q-2**32,Q).to(torch.int32).view(-1).contiguous()
 return aj,Q,V*0x01010101
def _xe(weight,m,cfg,cls=None):
 op=(cls or _j8)(cfg)
 if m!=op.mt*8 or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(op.n,op.k):
  return None
 F=_x7(weight,cfg)
 if F is None:
  return None
 I,O,N=F
 fn=_dc(op)
 cs,ce,b4=from_dlpack(I,assumed_align=16),from_dlpack(O,assumed_align=16),cutlass.Uint32(N)
 def runner(x):
  y=torch.empty((m,op.n),dtype=torch.bfloat16,device=x.device)
  fn(cs,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),ce,b4,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.held=(I,O)
 return runner
_kH=(2,1,16,1,2,0,0,0,0)
def _xf(weight,m=None,n=None,k=None):
 if(m,n,k)!=(16,_mc,_mb):
  return None
 return _xe(weight,16,_kH)
def _pooler_m016_compile_all():
 _dc(_j8(_kH))
_kJ,_kI=2304,8192
_ap,_eJ=cutlass.Uint32,cutlass.Float32
@qkv_gate_m128_dsl_user_op
def _xl(addr,pol,*,loc=None,ip=None):
 a=cutlass.Int64(addr).ir_value(loc=loc,ip=ip)
 if pol is None:
  F,I,N='ld.global.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',[a]
 elif isinstance(pol,str):
  F=('{ .reg .b64 q; createpolicy.fractional.L2::evict_first.b64 q, 1.0; ''ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], q; }')
  I,N='=r,=r,=r,=r,l',[a]
 else:
  F='ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {$0,$1,$2,$3}, [$4], $5;'
  I,N='=r,=r,=r,=r,l,l',[a,cutlass.Uint64(pol).ir_value(loc=loc,ip=ip)]
 Q=qkv_gate_m128_llvm.inline_asm(_p(4),N,F,I,has_side_effects=True,loc=loc,ip=ip)
 return _q(Q,4,_ap,loc,ip)
@qkv_gate_m128_dsl_user_op
def _xm(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_ap,loc,ip)
@qkv_gate_m128_dsl_user_op
def _xk(addr,*,loc=None,ip=None):
 return _ap(qkv_gate_m128_llvm.inline_asm(_ap.mlir_type,[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.u32 $0, [$1];','=r,l',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _nV(key,*,loc=None,ip=None):
 _P('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; ''trap; Z${:uid}: }','r,~{memory}',_ap(key),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _vr(a,*,loc=None,ip=None):
 return _ap(_X(_ap.mlir_type,'shf.l.wrap.b32 $0, $1, $1, 4;','=r,r',a,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _gi(a,b,sel,*,loc=None,ip=None):
 return _ap(_X(_ap.mlir_type,f'prmt.b32 $0, $1, $2, {sel};','=r,r,r',a,b,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _xn(c,a,b0,b1,*,loc=None,ip=None):
 F=_X(_p(4,'f32'),'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, ''{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',*a,b0,b1,*c,loc=loc,ip=ip)
 return _q(F,4,_eJ,loc,ip)
@qkv_gate_m128_dsl_user_op
def _we(addr,v,*,loc=None,ip=None):
 _P('st.shared.v4.f32 [$0], {$1,$2,$3,$4};','r,f,f,f,f,~{memory}',_ap(addr),*v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _nW(addr,*,loc=None,ip=None):
 return _eJ(qkv_gate_m128_llvm.inline_asm(_eJ.mlir_type,[_ap(addr).ir_value(loc=loc,ip=ip)],'ld.shared.f32 $0, [$1];','=f,r',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _vq(a,ep,nxt,my_e,u,*,loc=None,ip=None):
 I=qkv_gate_m128_llvm.inline_asm(_p(18),[v.ir_value(loc=loc,ip=ip)for v in(my_e,*a,ep,nxt)],_ca(u),','.join(['=r']*18+['r']+[str(i)for i in range(18)]),has_side_effects=True,loc=loc,ip=ip)
 v=_q(I,18,_ap,loc,ip)
 return v[:16],v[16],v[17]
class _iX:
 def __init__(self,cfg):
  self.mt,self.wr,self.wk,self.st,self.minb,self.ev,self.pf,self.xa,self.cut=cfg[:9]
  self.n,self.k=cfg[9:11]if len(cfg)>9 else(_kJ,_kI)
  self.nw=self.wr*self.wk
  self.nt=32*self.nw
  self.ku=self.k//(64*self.wk)
  self.ctas=self.n//(16*self.wr)
  assert self.n%(16*self.wr)==0 and self.k%(64*self.wk)==0 and self.ku<63
  self.g=self.ctas*self.nw
  self.ni=self.wr*self.mt*32
  self.smem=self.wk*self.ni*16
 def xfrags(self,xbase,s):
  return[_xm(xbase+(n*8*self.k+s*64)*2+h*16)for n in range(self.mt)for h in range(2)]
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32,stream:cuda.CUstream):
  F={'min_blocks_per_mp':self.minb}if self.minb else{}
  self.kernel(wb,x,y,esc,base4).launch(use_pdl=True,grid=(self.ctas,1,1),block=(self.nt,1,1),max_number_threads=(self.nt,1,1),smem=self.smem,stream=stream,**F)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32):
  _H()
  O,_,_=cute.arch.thread_idx()
  V,_,_=cute.arch.block_idx()
  Q=O>>5
  F=O&31
  aE=Q%self.wr
  an=Q//self.wr
  gw=V*self.nw+Q
  ustep=self.g*1536
  wbase=wb.iterator.toint()+cutlass.Int64(gw*1536+F*16)
  xbase=x.iterator.toint()+cutlass.Int64(((F>>2)*self.k+an*(self.ku*64)+(F&3)*16)*2)
  pol=_iW()if cutlass.const_expr(self.ev==1)else('inline'if cutlass.const_expr(self.ev==2)else None)
  if cutlass.const_expr(self.pf>0):
   if O==0:
    aj=wb.iterator.toint()+cutlass.Int64(V*(self.nw*1536))
    for ps in cutlass.range_constexpr(self.st,min(self.ku,self.st+self.pf)):
     _c2(aj+ps*ustep,self.nw*1536)
  ae=_xk(esc.iterator.toint()+cutlass.Int64((gw*32+F)*4))
  W,X={},{}
  def load_w(s):
   W[s]=[_xl(wbase+s*ustep+l*512,pol)for l in range(3)]
  def load_x(s):
   X[s]=self.xfrags(xbase,s)
  for s in cutlass.range_constexpr(self.st):
   load_w(s)
   if cutlass.const_expr(self.cut):
    _nV(base4)
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  if cutlass.const_expr(self.xa):
   for s in cutlass.range_constexpr(self.st):
    load_x(s)
  Y=[_eJ(0.0)]*(4*self.mt)
  ep=_ap(0)
  am=_ap(cute.arch.shuffle_sync(ae,0))
  for s in cutlass.range_constexpr(self.ku):
   lw,cw=W[s][0]+W[s][1],W[s][2]
   a=[]
   for q in cutlass.range_constexpr(4):
    h0=(cw[q]&_ap(0x87878787))+base4
    h1=(_vr(cw[q])&_ap(0x87878787))+base4
    a+=[_gi(lw[2*q],h0,0x5140),_gi(lw[2*q],h0,0x7362),_gi(lw[2*q+1],h1,0x5140),_gi(lw[2*q+1],h1,0x7362)]
   if cutlass.const_expr(not self.xa):
    load_x(s)
   if cutlass.const_expr(s+self.st<self.ku):
    if cutlass.const_expr(self.xa):
     load_x(s+self.st)
    load_w(s+self.st)
    if cutlass.const_expr(self.cut):
     _nV(base4)
    if cutlass.const_expr(self.pf>0):
     if O==0:
      if cutlass.const_expr(s+self.st+self.pf<self.ku):
       _c2(wb.iterator.toint()+cutlass.Int64(V*(self.nw*1536))+(s+self.st+self.pf)*ustep,self.nw*1536)
   a,ep,am=_vq(a,ep,am,ae,s)
   xs=X[s]
   for n in cutlass.range_constexpr(self.mt):
    b=xs[2*n]+xs[2*n+1]
    c=Y[4*n:4*n+4]
    for q in cutlass.range_constexpr(4):
     c=_xn(c,a[4*q:4*q+4],b[2*q],b[2*q+1])
    Y[4*n:4*n+4]=c
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16)
  sb=_ap(sm.toint())
  for n in cutlass.range_constexpr(self.mt):
   _we(sb+_ap((an*self.ni+(aE*self.mt+n)*32+F)*16),Y[4*n:4*n+4])
  cute.arch.sync_threads()
  for i0 in cutlass.range_constexpr(0,self.ni*4,self.nt):
   i=O+i0
   if i<self.ni*4:
    v=_nW(sb+_ap(i*4))
    for p in cutlass.range_constexpr(1,self.wk):
     v=v+_nW(sb+_ap((p*self.ni*4+i)*4))
    N,al=i>>2,i&3
    Z,I=N&31,N>>5
    aw,ap=I%self.mt,I//self.mt
    aC=(V*self.wr+ap)*16+(Z>>2)+8*(al>>1)
    aD=aw*8+2*(Z&3)+(al&1)
    _c3(y.iterator.toint()+cutlass.Int64((aD*self.n+aC)*2),v)
def _wd(w,cfg):
 F=_iX(cfg)
 n,k=F.n,F.k
 assert tuple(w.shape)==(n,k)
 aq=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 v=aq.view(n//16,2,8,k//64,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(n//16,k//64,32,32)
 ah=(v>>8)&127
 aw=torch.bincount(ah.flatten(),minlength=128)
 V=int(torch.stack([aw[b:b+8].sum()for b in range(121)]).argmax())
 d=ah-V
 Z=(d>=0)&(d<8)
 f=(torch.where(Z,d,torch.zeros_like(d))|(((v>>15)&1)<<7)).long().view(n//16,k//64,32,4,2,4)
 sh=torch.arange(4,device=w.device).long()*8
 aD,ap=(f[...,0,:]<<sh).sum(-1),(f[...,1,:]<<sh).sum(-1)
 O=(aD|(((ap>>4)|(ap<<28))&0xFFFFFFFF)).to(torch.int64)
 O=torch.where(O>=2**31,O-2**32,O).to(torch.int32).contiguous().view(torch.uint8)
 lo=(v&255).to(torch.uint8)
 an=torch.stack([lo[...,:16],lo[...,16:],O.view(n//16,k//64,32,16)],dim=2).reshape(n//16,k//64,1536)
 aE=torch.arange(F.ku,device=w.device).view(F.ku,1)
 gw=torch.arange(F.g,device=w.device).view(1,F.g)
 aA,ak=gw//F.nw,gw%F.nw
 rt=aA*F.wr+ak%F.wr
 ch=(ak//F.wr)*F.ku+aE
 aj=an[rt.expand(F.ku,F.g).reshape(-1),ch.reshape(-1)].contiguous().view(-1)
 Q=torch.full((F.g,_l),-1,dtype=torch.int64,device=w.device)
 er,ec,el,ev=(~Z).nonzero().unbind(1)
 if er.numel():
  I=(er//F.wr)*F.nw+(ec//F.ku)*F.wr+er%F.wr
  Y=ec%F.ku
  N=torch.argsort(I*64+Y)
  I,Y,el,ev,x7=I[N],Y[N],el[N],ev[N],(ah[er,ec,el,ev]^V)[N]
  ae=torch.bincount(I,minlength=F.g)
  if int(ae.max())>_l:
   return None
  ax=torch.arange(I.numel(),device=w.device)-(torch.cumsum(ae,0)-ae)[I]
  Q[I,ax]=Y<<26|el<<21|(ev>>1)<<17|(ev&1)<<16|x7
 Q=torch.where(Q>=2**31,Q-2**32,Q).to(torch.int32).view(-1).contiguous()
 return aj,Q,V*0x01010101
def _vo(weight,m,cfg,cls=None):
 op=(cls or _iX)(cfg)
 if m!=op.mt*8 or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(op.n,op.k):
  return None
 F=_wd(weight,cfg)
 if F is None:
  return None
 I,O,N=F
 fn=_dc(op)
 cs,ce,b4=from_dlpack(I,assumed_align=16),from_dlpack(O,assumed_align=16),cutlass.Uint32(N)
 def runner(x):
  y=torch.empty((m,op.n),dtype=torch.bfloat16,device=x.device)
  fn(cs,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),ce,b4,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.held=(I,O)
 return runner
_jl=(1,1,16,1,2,0,0,0,0)
def _vp(weight,m=None,n=None,k=None):
 if(m,n,k)!=(8,_kJ,_kI):
  return None
 return _vo(weight,8,_jl)
def _qkv_gate_m008_compile_all():
 _dc(_iX(_jl))
_sO,_x3=8192,1024
_aX,_jr=cutlass.Uint32,cutlass.Float32
@qkv_gate_m128_dsl_user_op
def _Du(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_aX,loc,ip)
@qkv_gate_m128_dsl_user_op
def _uF(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_aX,loc,ip)
@qkv_gate_m128_dsl_user_op
def _tz(addr,ok,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip),_aX(ok).ir_value(loc=loc,ip=ip)],'{ .reg .pred p; setp.ne.u32 p, $5, 0; mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; ''mov.u32 $3, 0; @p ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4]; }','=r,=r,=r,=r,l,r',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_aX,loc,ip)
@qkv_gate_m128_dsl_user_op
def _Dt(addr,*,loc=None,ip=None):
 return _aX(qkv_gate_m128_llvm.inline_asm(_aX.mlir_type,[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.u32 $0, [$1];','=r,l',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _js(key,*,loc=None,ip=None):
 _P('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; ''trap; Z${:uid}: }','r,~{memory}',_aX(key),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _B1(a,*,loc=None,ip=None):
 return _aX(_X(_aX.mlir_type,'shf.l.wrap.b32 $0, $1, $1, 4;','=r,r',a,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _k2(a,b,sel,*,loc=None,ip=None):
 return _aX(_X(_aX.mlir_type,f'prmt.b32 $0, $1, $2, {sel};','=r,r,r',a,b,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _Dv(c,a,b0,b1,*,loc=None,ip=None):
 F=_X(_p(4,'f32'),'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, ''{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',*a,b0,b1,*c,loc=loc,ip=ip)
 return _q(F,4,_jr,loc,ip)
@qkv_gate_m128_dsl_user_op
def _CM(addr,v,*,loc=None,ip=None):
 _P('st.shared.v4.f32 [$0], {$1,$2,$3,$4};','r,f,f,f,f,~{memory}',_aX(addr),*v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _uE(addr,*,loc=None,ip=None):
 return _jr(qkv_gate_m128_llvm.inline_asm(_jr.mlir_type,[_aX(addr).ir_value(loc=loc,ip=ip)],'ld.shared.f32 $0, [$1];','=f,r',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _sQ(a,ep,nxt,my_e,u,*,loc=None,ip=None):
 I=qkv_gate_m128_llvm.inline_asm(_p(18),[v.ir_value(loc=loc,ip=ip)for v in(my_e,*a,ep,nxt)],_ca(u),','.join(['=r']*18+['r']+[str(i)for i in range(18)]),has_side_effects=True,loc=loc,ip=ip)
 v=_q(I,18,_aX,loc,ip)
 return v[:16],v[16],v[17]
class _k1:
 def __init__(self,cfg):
  self.mt,self.rt,self.wr,self.wk,self.st,self.minb,self.cut,self.ntok,self.n,self.k,self.dq=cfg
  self.nw=self.wr*self.wk
  self.nt=32*self.nw
  self.ku=self.k//(64*self.wk)
  self.vr=self.wr*self.rt
  self.ctas=self.n//(16*self.vr)
  assert self.n%(16*self.vr)==0 and self.k%(64*self.wk)==0
  assert self.ku*self.rt<63
  assert 8*(self.mt-1)<self.ntok<=8*self.mt
  self.g=self.ctas*self.nw
  self.ws=self.rt*1536
  self.ni=self.vr*self.mt*32
  self.smem=self.wk*self.ni*16
  self.xs=self.mt
  self.mq=self.mt
 def xfrag(self,xbase,n,s,lane):
  a=xbase+(n*8*self.k+s*64)*2
  if cutlass.const_expr(self.ntok<8*self.mt and n==self.mt-1):
   F=_aX((lane>>2)<self.ntok-8*n)
   return _tz(a,F)+_tz(a+16,F)
  return _uF(a)+_uF(a+16)
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32,stream:cuda.CUstream):
  F={'min_blocks_per_mp':self.minb}if self.minb else{}
  self.kernel(wb,x,y,esc,base4).launch(use_pdl=True,grid=(self.ctas,1,1),block=(self.nt,1,1),max_number_threads=(self.nt,1,1),smem=self.smem,stream=stream,**F)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32):
  _H()
  ae,_,_=cute.arch.thread_idx()
  aj,_,_=cute.arch.block_idx()
  Q=ae>>5
  F=ae&31
  ay=Q%self.wr
  am=Q//self.wr
  gw=aj*self.nw+Q
  ustep=self.g*self.ws
  wbase=wb.iterator.toint()+cutlass.Int64(gw*self.ws+F*16)
  ag=F>>2
  if cutlass.const_expr(self.ntok<8):
   ag=(F>>2)%self.ntok
  Y=x.iterator.toint()+cutlass.Int64((ag*self.k+am*(self.ku*64)+(F&3)*16)*2)
  O=_Dt(esc.iterator.toint()+cutlass.Int64((gw*32+F)*4))
  W,X={},{}
  def load_unit(s,r):
   return[_Du(wbase+s*ustep+r*1536+l*512)for l in range(3)]
  def load_w(s):
   W[s]=[load_unit(s,r)for r in range(self.rt)]
  def decode(u):
   F,N=u[0]+u[1],u[2]
   a=[]
   for q in cutlass.range_constexpr(4):
    O=(N[q]&_aX(0x87878787))+base4
    Q=(_B1(N[q])&_aX(0x87878787))+base4
    a+=[_k2(F[2*q],O,0x5140),_k2(F[2*q],O,0x7362),_k2(F[2*q+1],Q,0x5140),_k2(F[2*q+1],Q,0x7362)]
   return a
  def mmas(r,a,xs):
   for n in cutlass.range_constexpr(self.mq):
    b=xs[n%self.xs]
    o=4*(r*self.mt+n)
    c=acc[o:o+4]
    for q in cutlass.range_constexpr(4):
     c=_Dv(c,a[4*q:4*q+4],b[2*q],b[2*q+1])
    acc[o:o+4]=c
  for s in cutlass.range_constexpr(self.st):
   load_w(s)
   if cutlass.const_expr(self.cut&1):
    _js(base4)
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  acc=[_jr(0.0)]*(4*self.mt*self.rt)
  ep=_aX(0)
  V=_aX(cute.arch.shuffle_sync(O,0))
  for s in cutlass.range_constexpr(self.ku):
   if cutlass.const_expr(self.dq==0):
    A=[decode(W[s][r])for r in range(self.rt)]
    X[s]=[self.xfrag(Y,n,s,F)for n in range(self.xs)]
    if cutlass.const_expr(s+self.st<self.ku):
     load_w(s+self.st)
     if cutlass.const_expr(self.cut&1):
      _js(base4)
    for r in cutlass.range_constexpr(self.rt):
     A[r],ep,V=_sQ(A[r],ep,V,O,s*self.rt+r)
    for r in cutlass.range_constexpr(self.rt):
     mmas(r,A[r],X[s])
   else:
    if cutlass.const_expr(self.cut&2):
     _js(base4)
    X[s]=[self.xfrag(Y,n,s,F)for n in range(self.xs)]
    for r in cutlass.range_constexpr(self.rt):
     a=decode(W[s][r])
     if cutlass.const_expr(self.dq==2 and s+self.st<self.ku):
      W.setdefault(s+self.st,[None]*self.rt)[r]=load_unit(s+self.st,r)
      if cutlass.const_expr(self.cut&1):
       _js(base4)
     a,ep,V=_sQ(a,ep,V,O,s*self.rt+r)
     mmas(r,a,X[s])
     if cutlass.const_expr(self.dq==1 and s+self.st<self.ku):
      W.setdefault(s+self.st,[None]*self.rt)[r]=load_unit(s+self.st,r)
      if cutlass.const_expr(self.cut&1):
       _js(base4)
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16)
  sb=_aX(sm.toint())
  for r in cutlass.range_constexpr(self.rt):
   for n in cutlass.range_constexpr(self.mt):
    o=4*(r*self.mt+n)
    _CM(sb+_aX((am*self.ni+((ay*self.rt+r)*self.mt+n)*32+F)*16),acc[o:o+4])
  cute.arch.sync_threads()
  for i0 in cutlass.range_constexpr(0,self.ni*4,self.nt):
   i=ae+i0
   if i<self.ni*4:
    N,ak=i>>2,i&3
    Z,I=N&31,N>>5
    aq,an=I%self.mt,I//self.mt
    al=aq*8+2*(Z&3)+(ak&1)
    if al<self.ntok:
     v=_uE(sb+_aX(i*4))
     for p in cutlass.range_constexpr(1,self.wk):
      v=v+_uE(sb+_aX((p*self.ni*4+i)*4))
     ax=(aj*self.vr+an)*16+(Z>>2)+8*(ak>>1)
     _c3(y.iterator.toint()+cutlass.Int64((al*self.n+ax)*2),v)
def _CL(w,cfg):
 F=_k1(cfg)
 n,k=F.n,F.k
 assert tuple(w.shape)==(n,k)
 aw=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 v=aw.view(n//16,2,8,k//64,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(n//16,k//64,32,32)
 aj=(v>>8)&127
 ay=torch.bincount(aj.flatten(),minlength=128)
 V=int(torch.stack([ay[b:b+8].sum()for b in range(121)]).argmax())
 d=aj-V
 Z=(d>=0)&(d<8)
 f=(torch.where(Z,d,torch.zeros_like(d))|(((v>>15)&1)<<7)).long().view(n//16,k//64,32,4,2,4)
 sh=torch.arange(4,device=w.device).long()*8
 aF,aq=(f[...,0,:]<<sh).sum(-1),(f[...,1,:]<<sh).sum(-1)
 O=(aF|(((aq>>4)|(aq<<28))&0xFFFFFFFF)).to(torch.int64)
 O=torch.where(O>=2**31,O-2**32,O).to(torch.int32).contiguous().view(torch.uint8)
 lo=(v&255).to(torch.uint8)
 ap=torch.stack([lo[...,:16],lo[...,16:],O.view(n//16,k//64,32,16)],dim=2).reshape(n//16,k//64,1536)
 aH=torch.arange(F.ku,device=w.device).view(F.ku,1,1)
 gw=torch.arange(F.g,device=w.device).view(1,F.g,1)
 aG=torch.arange(F.rt,device=w.device).view(1,1,F.rt)
 aC,al=gw//F.nw,gw%F.nw
 an=(aC*F.wr+al%F.wr)*F.rt+aG
 ch=(al//F.wr)*F.ku+aH
 au=(F.ku,F.g,F.rt)
 ak=ap[an.expand(au).reshape(-1),ch.expand(au).reshape(-1)].contiguous().view(-1)
 Q=torch.full((F.g,_l),-1,dtype=torch.int64,device=w.device)
 er,ec,el,ev=(~Z).nonzero().unbind(1)
 if er.numel():
  I=(er//F.vr)*F.nw+(ec//F.ku)*F.wr+(er%F.vr)//F.rt
  Y=(ec%F.ku)*F.rt+er%F.rt
  N=torch.argsort(I*64+Y)
  I,Y,el,ev,x7=I[N],Y[N],el[N],ev[N],(aj[er,ec,el,ev]^V)[N]
  ae=torch.bincount(I,minlength=F.g)
  if int(ae.max())>_l:
   return None
  az=torch.arange(I.numel(),device=w.device)-(torch.cumsum(ae,0)-ae)[I]
  Q[I,az]=Y<<26|el<<21|(ev>>1)<<17|(ev&1)<<16|x7
 Q=torch.where(Q>=2**31,Q-2**32,Q).to(torch.int32).view(-1).contiguous()
 return ak,Q,V*0x01010101
def _e1(op):
 return cute.compile(op,_R(cutlass.Uint8,(op.n*op.k*3//2,)),_R(cutlass.BFloat16,(op.ntok,op.k)),_R(cutlass.BFloat16,(op.ntok,op.n)),_R(cutlass.Int32,(op.g*_l,)),cutlass.Uint32(0),cuda.CUstream(0),options=_iV)
def _sP(weight,m,cfg,cls=None):
 op=(cls or _k1)(cfg)
 if m!=op.ntok or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(op.n,op.k):
  return None
 F=_CL(weight,cfg)
 if F is None:
  return None
 I,O,N=F
 fn=_e1(op)
 cs,ce,b4=from_dlpack(I,assumed_align=16),from_dlpack(O,assumed_align=16),cutlass.Uint32(N)
 def runner(x):
  y=torch.empty((m,op.n),dtype=torch.bfloat16,device=x.device)
  fn(cs,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),ce,b4,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.held=(I,O)
 return runner
_p3=(2,1,1,8,1,4,0,16,8192,1024,1)
def _B0(weight,m=None,n=None,k=None):
 if(m,n,k)!=(16,_sO,_x3):
  return None
 return _sP(weight[:_sO],16,_p3)
def _o_m016_compile_all():
 _e1(_k1(_p3))
_sK,_x2=8192,1024
_ao,_gw=cutlass.Uint32,cutlass.Float32
@qkv_gate_m128_dsl_user_op
def _Dq(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_ao,loc,ip)
@qkv_gate_m128_dsl_user_op
def _uB(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_ao,loc,ip)
@qkv_gate_m128_dsl_user_op
def _tu(addr,ok,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip),_ao(ok).ir_value(loc=loc,ip=ip)],'{ .reg .pred p; setp.ne.u32 p, $5, 0; mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; ''mov.u32 $3, 0; @p ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4]; }','=r,=r,=r,=r,l,r',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_ao,loc,ip)
@qkv_gate_m128_dsl_user_op
def _Dp(addr,*,loc=None,ip=None):
 return _ao(qkv_gate_m128_llvm.inline_asm(_ao.mlir_type,[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.u32 $0, [$1];','=r,l',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _jq(key,*,loc=None,ip=None):
 _P('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; ''trap; Z${:uid}: }','r,~{memory}',_ao(key),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _BV(a,*,loc=None,ip=None):
 return _ao(_X(_ao.mlir_type,'shf.l.wrap.b32 $0, $1, $1, 4;','=r,r',a,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _kZ(a,b,sel,*,loc=None,ip=None):
 return _ao(_X(_ao.mlir_type,f'prmt.b32 $0, $1, $2, {sel};','=r,r,r',a,b,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _Dr(c,a,b0,b1,*,loc=None,ip=None):
 F=_X(_p(4,'f32'),'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, ''{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',*a,b0,b1,*c,loc=loc,ip=ip)
 return _q(F,4,_gw,loc,ip)
@qkv_gate_m128_dsl_user_op
def _op(addr,v,*,loc=None,ip=None):
 _P('st.shared.v4.f32 [$0], {$1,$2,$3,$4};','r,f,f,f,f,~{memory}',_ao(addr),*v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _h6(addr,*,loc=None,ip=None):
 return _gw(qkv_gate_m128_llvm.inline_asm(_gw.mlir_type,[_ao(addr).ir_value(loc=loc,ip=ip)],'ld.shared.f32 $0, [$1];','=f,r',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _sL(a,ep,nxt,my_e,u,*,loc=None,ip=None):
 I=qkv_gate_m128_llvm.inline_asm(_p(18),[v.ir_value(loc=loc,ip=ip)for v in(my_e,*a,ep,nxt)],_ca(u),','.join(['=r']*18+['r']+[str(i)for i in range(18)]),has_side_effects=True,loc=loc,ip=ip)
 v=_q(I,18,_ao,loc,ip)
 return v[:16],v[16],v[17]
class _oo:
 def __init__(self,cfg):
  self.mt,self.rt,self.wr,self.wk,self.st,self.minb,self.cut,self.ntok,self.n,self.k,self.dq=cfg
  self.nw=self.wr*self.wk
  self.nt=32*self.nw
  self.ku=self.k//(64*self.wk)
  self.vr=self.wr*self.rt
  self.ctas=self.n//(16*self.vr)
  assert self.n%(16*self.vr)==0 and self.k%(64*self.wk)==0
  assert self.ku*self.rt<63
  assert 8*(self.mt-1)<self.ntok<=8*self.mt
  self.g=self.ctas*self.nw
  self.ws=self.rt*1536
  self.ni=self.vr*self.mt*32
  self.smem=self.wk*self.ni*16+16+16384+512
  self.xs=self.mt
  self.mq=self.mt
 def xfrag(self,xbase,n,s,lane):
  a=xbase+(n*8*self.k+s*64)*2
  if cutlass.const_expr(self.ntok<8*self.mt and n==self.mt-1):
   F=_ao((lane>>2)<self.ntok-8*n)
   return _tu(a,F)+_tu(a+16,F)
  return _uB(a)+_uB(a+16)
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32,mS:cute.Tensor,aux:cute.Tensor,x2:cute.Tensor,stream:cuda.CUstream):
  F={'min_blocks_per_mp':self.minb}if self.minb else{}
  self.kernel(wb,x,y,esc,base4,mS,aux,x2).launch(use_pdl=True,grid=(self.ctas,1,1),block=(self.nt,1,1),max_number_threads=(self.nt,1,1),smem=self.smem,stream=stream,**F)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32,mS:cute.Tensor,aux:cute.Tensor,x2:cute.Tensor):
  _H()
  Q,_,_=cute.arch.thread_idx()
  Y,_,_=cute.arch.block_idx()
  Z=Q>>5
  F=Q&31
  aQ=Z%self.wr
  aE=Z//self.wr
  gw=Y*self.nw+Z
  ustep=self.g*self.ws
  wbase=wb.iterator.toint()+cutlass.Int64(gw*self.ws+F*16)
  ay=F>>2
  if cutlass.const_expr(self.ntok<8):
   ay=(F>>2)%self.ntok
  al=x.iterator.toint()+cutlass.Int64((ay*self.k+aE*(self.ku*64)+(F&3)*16)*2)
  ah=_Dp(esc.iterator.toint()+cutlass.Int64((gw*32+F)*4))
  W,X={},{}
  def load_unit(s,r):
   return[_Dq(wbase+s*ustep+r*1536+l*512)for l in range(3)]
  def load_w(s):
   W[s]=[load_unit(s,r)for r in range(self.rt)]
  def decode(u):
   F,N=u[0]+u[1],u[2]
   a=[]
   for q in cutlass.range_constexpr(4):
    O=(N[q]&_ao(0x87878787))+base4
    Q=(_BV(N[q])&_ao(0x87878787))+base4
    a+=[_kZ(F[2*q],O,0x5140),_kZ(F[2*q],O,0x7362),_kZ(F[2*q+1],Q,0x5140),_kZ(F[2*q+1],Q,0x7362)]
   return a
  def mmas(r,a,xs):
   for n in cutlass.range_constexpr(self.mq):
    b=xs[n%self.xs]
    o=4*(r*self.mt+n)
    c=acc[o:o+4]
    for q in cutlass.range_constexpr(4):
     c=_Dr(c,a[4*q:4*q+4],b[2*q],b[2*q+1])
    acc[o:o+4]=c
  I=_ao(cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16).toint())+_ao(self.wk*self.ni*16)
  if Q==0:
   _L(cutlass.Int32(I),cutlass.Int32(1))
   cute.arch.mbarrier_init_fence()
   _ac(cutlass.Int32(I),cutlass.Int32(16384))
   _a3(cutlass.Int32(I+_ao(16)),aux.iterator.toint()+cutlass.Int64((_s+Y*4096)*4),cutlass.Int32(16384),cutlass.Int32(I))
  cute.arch.sync_threads()
  aI=(Q>>2)&31
  V=Y*16+(aI>>2)+8*((Q&3)>>1)
  an=aux.iterator.toint()+cutlass.Int64(_lB*4)
  aN=_gd(mS.iterator.toint()+cutlass.Int64(V*4))
  aG=_gd(an+cutlass.Int64(V*4))
  aH=_gd(an+cutlass.Int64((8192+V)*4))
  aq=_gd(an+cutlass.Int64((16384+V)*4))
  for s in cutlass.range_constexpr(self.st):
   load_w(s)
   if cutlass.const_expr(self.cut&1):
    _jq(base4)
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  acc=[_gw(0.0)]*(4*self.mt*self.rt)
  ep=_ao(0)
  aj=_ao(cute.arch.shuffle_sync(ah,0))
  for s in cutlass.range_constexpr(self.ku):
   if cutlass.const_expr(self.dq==0):
    A=[decode(W[s][r])for r in range(self.rt)]
    X[s]=[self.xfrag(al,n,s,F)for n in range(self.xs)]
    if cutlass.const_expr(s+self.st<self.ku):
     load_w(s+self.st)
     if cutlass.const_expr(self.cut&1):
      _jq(base4)
    for r in cutlass.range_constexpr(self.rt):
     A[r],ep,aj=_sL(A[r],ep,aj,ah,s*self.rt+r)
    for r in cutlass.range_constexpr(self.rt):
     mmas(r,A[r],X[s])
   else:
    if cutlass.const_expr(self.cut&2):
     _jq(base4)
    X[s]=[self.xfrag(al,n,s,F)for n in range(self.xs)]
    for r in cutlass.range_constexpr(self.rt):
     a=decode(W[s][r])
     if cutlass.const_expr(self.dq==2 and s+self.st<self.ku):
      W.setdefault(s+self.st,[None]*self.rt)[r]=load_unit(s+self.st,r)
      if cutlass.const_expr(self.cut&1):
       _jq(base4)
     a,ep,aj=_sL(a,ep,aj,ah,s*self.rt+r)
     mmas(r,a,X[s])
     if cutlass.const_expr(self.dq==1 and s+self.st<self.ku):
      W.setdefault(s+self.st,[None]*self.rt)[r]=load_unit(s+self.st,r)
      if cutlass.const_expr(self.cut&1):
       _jq(base4)
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16)
  sb=_ao(sm.toint())
  for r in cutlass.range_constexpr(self.rt):
   for n in cutlass.range_constexpr(self.mt):
    o=4*(r*self.mt+n)
    _op(sb+_ao((aE*self.ni+((aQ*self.rt+r)*self.mt+n)*32+F)*16),acc[o:o+4])
  cute.arch.sync_threads()
  for i0 in cutlass.range_constexpr(0,self.ni*4,self.nt):
   i=Q+i0
   if i<self.ni*4:
    ag,aB=i>>2,i&3
    am,ae=ag&31,ag>>5
    aM,aF=ae%self.mt,ae//self.mt
    aP=aM*8+2*(am&3)+(aB&1)
    if aP<self.ntok:
     v=_h6(sb+_ao(i*4))
     for p in cutlass.range_constexpr(1,self.wk):
      v=v+_h6(sb+_ao((p*self.ni*4+i)*4))
     ak=(Y*self.vr+aF)*16+(am>>2)+8*(aB>>1)
     N=aG*aN
     O=aH*v
     _c3(x2.iterator.toint()+cutlass.Int64(ak*2),aq*N)
     _c3(x2.iterator.toint()+cutlass.Int64((8192+ak)*2),aq*O)
     aC=aux.iterator.toint()+cutlass.Int64((_jM+ak)*4)
     _ij(aC,N)
     _ij(aC+cutlass.Int64(8192*4),O)
     aD=I+_ao(16+16384)+_ao((ak-Y*16)*32)
     _op(aD,[N,O,v*v,N*N])
     _op(aD+_ao(16),[N*O,O*O,v,v])
  cute.arch.sync_threads()
  ax=I+_ao(16+16384)
  if Z==0:
   q=[_h6(ax+_ao((F&15)*32+8+4*j))for j in range(4)]
   for o in cutlass.range_constexpr(4):
    q=[a+cute.arch.shuffle_sync_bfly(a,offset=8>>o)for a in q]
   if F==0:
    aJ=aux.iterator.toint()+cutlass.Int64((_oL+Y*4)*4)
    for j in cutlass.range_constexpr(4):
     _ij(aJ+cutlass.Int64(4*j),q[j])
  _h(cutlass.Int32(I),cutlass.Int32(0))
  ap=_gw(0.0)
  aw=_gw(0.0)
  for i in cutlass.range_constexpr(16):
   w=_h6(I+_ao(16+(i*256)*4)+_ao(Q*4))
   ap=ap+w*_h6(ax+_ao(i*32))
   aw=aw+w*_h6(ax+_ao(i*32+4))
  au=aux.iterator.toint()+cutlass.Int64((_lC+Y*256+Q)*4)
  _ij(au,ap)
  _ij(au+cutlass.Int64(256*512*4),aw)
def _CG(w,cfg):
 F=_oo(cfg)
 n,k=F.n,F.k
 assert tuple(w.shape)==(n,k)
 aw=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 v=aw.view(n//16,2,8,k//64,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(n//16,k//64,32,32)
 aj=(v>>8)&127
 ay=torch.bincount(aj.flatten(),minlength=128)
 V=int(torch.stack([ay[b:b+8].sum()for b in range(121)]).argmax())
 d=aj-V
 Z=(d>=0)&(d<8)
 f=(torch.where(Z,d,torch.zeros_like(d))|(((v>>15)&1)<<7)).long().view(n//16,k//64,32,4,2,4)
 sh=torch.arange(4,device=w.device).long()*8
 aF,aq=(f[...,0,:]<<sh).sum(-1),(f[...,1,:]<<sh).sum(-1)
 O=(aF|(((aq>>4)|(aq<<28))&0xFFFFFFFF)).to(torch.int64)
 O=torch.where(O>=2**31,O-2**32,O).to(torch.int32).contiguous().view(torch.uint8)
 lo=(v&255).to(torch.uint8)
 ap=torch.stack([lo[...,:16],lo[...,16:],O.view(n//16,k//64,32,16)],dim=2).reshape(n//16,k//64,1536)
 aH=torch.arange(F.ku,device=w.device).view(F.ku,1,1)
 gw=torch.arange(F.g,device=w.device).view(1,F.g,1)
 aG=torch.arange(F.rt,device=w.device).view(1,1,F.rt)
 aC,al=gw//F.nw,gw%F.nw
 an=(aC*F.wr+al%F.wr)*F.rt+aG
 ch=(al//F.wr)*F.ku+aH
 au=(F.ku,F.g,F.rt)
 ak=ap[an.expand(au).reshape(-1),ch.expand(au).reshape(-1)].contiguous().view(-1)
 Q=torch.full((F.g,_l),-1,dtype=torch.int64,device=w.device)
 er,ec,el,ev=(~Z).nonzero().unbind(1)
 if er.numel():
  I=(er//F.vr)*F.nw+(ec//F.ku)*F.wr+(er%F.vr)//F.rt
  Y=(ec%F.ku)*F.rt+er%F.rt
  N=torch.argsort(I*64+Y)
  I,Y,el,ev,x7=I[N],Y[N],el[N],ev[N],(aj[er,ec,el,ev]^V)[N]
  ae=torch.bincount(I,minlength=F.g)
  if int(ae.max())>_l:
   return None
  az=torch.arange(I.numel(),device=w.device)-(torch.cumsum(ae,0)-ae)[I]
  Q[I,az]=Y<<26|el<<21|(ev>>1)<<17|(ev&1)<<16|x7
 Q=torch.where(Q>=2**31,Q-2**32,Q).to(torch.int32).view(-1).contiguous()
 return ak,Q,V*0x01010101
def _q1(op):
 return cute.compile(op,_R(cutlass.Uint8,(op.n*op.k*3//2,)),_R(cutlass.BFloat16,(op.ntok,op.k)),_R(cutlass.BFloat16,(op.ntok,op.n)),_R(cutlass.Int32,(op.g*_l,)),cutlass.Uint32(0),_R(cutlass.Float32,(8192,)),_R(cutlass.Float32,(_qw,)),_R(cutlass.BFloat16,(2,8192)),cuda.CUstream(0),options=_iV)
def _BT(weight,m,cfg,cls=None):
 op=(cls or _oo)(cfg)
 if m!=op.ntok or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(op.n,op.k):
  return None
 F=_CG(weight,cfg)
 if F is None:
  return None
 I,O,N=F
 fn=_q1(op)
 cs,ce,b4=from_dlpack(I,assumed_align=16),from_dlpack(O,assumed_align=16),cutlass.Uint32(N)
 def runner(x,*ex):
  y=torch.empty((m,op.n),dtype=torch.bfloat16,device=x.device)
  fn(cs,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),ce,b4,*[from_dlpack(t,assumed_align=16)for t in ex],cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.held=(I,O)
 return runner
_pZ=(1,1,1,8,1,4,0,1,8192,1024,1)
def _BU(weight,m=None,n=None,k=None):
 if(m,n,k)!=(1,_sK,_x2):
  return None
 return _BT(weight[:_sK],1,_pZ)
def _o_m001_compile_all():
 _q1(_oo(_pZ))
_l_,_rW=4096,8192
_o2="--ptxas-options '--register-usage-level=8 --maxrregcount=120'"
_Q,_b9=cutlass.Uint32,cutlass.Float32
@qkv_gate_m128_dsl_user_op
def _kG(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_Q,loc,ip)
@qkv_gate_m128_dsl_user_op
def _o3(addr,ok,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip),_Q(ok).ir_value(loc=loc,ip=ip)],'{ .reg .pred p; setp.ne.u32 p, $5, 0; mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; ''mov.u32 $3, 0; @p ld.global.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4]; }','=r,=r,=r,=r,l,r',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_Q,loc,ip)
@qkv_gate_m128_dsl_user_op
def _y4(addr,*,loc=None,ip=None):
 return _Q(qkv_gate_m128_llvm.inline_asm(_Q.mlir_type,[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.u32 $0, [$1];','=r,l',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _f2(key,*,loc=None,ip=None):
 _P('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; ''trap; Z${:uid}: }','r,~{memory}',_Q(key),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _w_(a,*,loc=None,ip=None):
 return _Q(_X(_Q.mlir_type,'shf.l.wrap.b32 $0, $1, $1, 4;','=r,r',a,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _hy(a,b,sel,*,loc=None,ip=None):
 return _Q(_X(_Q.mlir_type,f'prmt.b32 $0, $1, $2, {sel};','=r,r,r',a,b,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _y5(c,a,b0,b1,*,loc=None,ip=None):
 F=_X(_p(4,'f32'),'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, ''{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',*a,b0,b1,*c,loc=loc,ip=ip)
 return _q(F,4,_b9,loc,ip)
@qkv_gate_m128_dsl_user_op
def _hz(addr,v,*,loc=None,ip=None):
 _P('st.shared.v4.f32 [$0], {$1,$2,$3,$4};','r,f,f,f,f,~{memory}',_Q(addr),*v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _dL(addr,*,loc=None,ip=None):
 return _b9(qkv_gate_m128_llvm.inline_asm(_b9.mlir_type,[_Q(addr).ir_value(loc=loc,ip=ip)],'ld.shared.f32 $0, [$1];','=f,r',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _nU(a,ep,nxt,my_e,u,*,loc=None,ip=None):
 I=qkv_gate_m128_llvm.inline_asm(_p(18),[v.ir_value(loc=loc,ip=ip)for v in(my_e,*a,ep,nxt)],_ca(u),','.join(['=r']*18+['r']+[str(i)for i in range(18)]),has_side_effects=True,loc=loc,ip=ip)
 v=_q(I,18,_Q,loc,ip)
 return v[:16],v[16],v[17]
class _j7:
 def __init__(self,cfg):
  self.mt,self.rt,self.wr,self.wk,self.st,self.minb,self.cut,self.ntok,self.n,self.k,self.dq=cfg[:11]
  self.lw=cfg[11]if len(cfg)>11 else 0
  self.ls=cfg[12]if len(cfg)>12 else 0
  self.nw=self.wr*self.wk
  self.nt=32*(self.nw+self.lw)
  self.ku=self.k//(64*self.wk)
  self.vr=self.wr*self.rt
  self.ctas=self.n//(16*self.vr)
  assert self.n%(16*self.vr)==0 and self.k%(64*self.wk)==0
  assert self.ku*self.rt<63
  assert 8*(self.mt-1)<self.ntok<=8*self.mt
  self.g=self.ctas*self.nw
  self.ws=self.rt*1536
  self.ni=self.vr*self.mt*32
  self.smem=self.wk*self.ni*16+16+512
  self.xs=self.mt
  self.mq=self.mt
 def xfrag(self,xbase,n,s,lane):
  a=xbase+(n*8*self.k+s*64)*2
  if cutlass.const_expr(self.ntok<8*self.mt and n==self.mt-1):
   F=_Q((lane>>2)<self.ntok-8*n)
   return _o3(a,F)+_o3(a+16,F)
  return _kG(a)+_kG(a+16)
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32,aux:cute.Tensor,tk:cute.Tensor,stream:cuda.CUstream):
  F={'min_blocks_per_mp':self.minb}if self.minb else{}
  if cutlass.const_expr(not self.lw):
   F['max_number_threads']=(self.nt,1,1)
  self.kernel(wb,x,y,esc,base4,aux,tk).launch(use_pdl=True,grid=(self.ctas,1,1),block=(self.nt,1,1),smem=self.smem,stream=stream,**F)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32,aux:cute.Tensor,tk:cute.Tensor):
  _H()
  N,_,_=cute.arch.thread_idx()
  V,_,_=cute.arch.block_idx()
  Q=N>>5
  O=N&31
  Z=_Q(cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16).toint())+_Q(self.wk*self.ni*16)
  if cutlass.const_expr(self.lw):
   if Q<self.nw:
    self.stream(wb,x,esc,base4,aux,tk,N,V,Q,O,Z)
   else:
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    self.logits(aux,tk,V,O,Z)
  else:
   self.stream(wb,x,esc,base4,aux,tk,N,V,Q,O,Z)
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16)
  sb=_Q(sm.toint())
  cute.arch.sync_threads()
  for i0 in cutlass.range_constexpr(0,self.ni*4,self.nt):
   i=N+i0
   if i<self.ni*4:
    I,ag=i>>2,i&3
    Y,F=I&31,I>>5
    an,ak=F%self.mt,F//self.mt
    aj=an*8+2*(Y&3)+(ag&1)
    if aj==0:
     v=_dL(sb+_Q(i*4))
     v1=_dL(sb+_Q((i+1)*4))
     for p in cutlass.range_constexpr(1,self.wk):
      v=v+_dL(sb+_Q((p*self.ni*4+i)*4))
      v1=v1+_dL(sb+_Q((p*self.ni*4+i+1)*4))
     ah=sb+_Q(self.wk*self.ni*16)
     v=_dL(ah+_Q(4))*(v+_dL(ah)*v1)
     ap=(V*self.vr+ak)*16+(Y>>2)+8*(ag>>1)
     _c3(y.iterator.toint()+cutlass.Int64((aj*self.n+ap)*2),v)
 @cute.jit
 def stream(self,wb,x,esc,base4,aux,tk,tid,cta,warp,lane,gsb):
  ag=warp%self.wr
  Z=warp//self.wr
  gw=cta*self.nw+warp
  ustep=self.g*self.ws
  wbase=wb.iterator.toint()+cutlass.Int64(gw*self.ws+lane*16)
  V=lane>>2
  if cutlass.const_expr(self.ntok<8):
   V=(lane>>2)%self.ntok
  O=x.iterator.toint()+cutlass.Int64((V*self.k+Z*(self.ku*64)+(lane&3)*16)*2)
  I=_y4(esc.iterator.toint()+cutlass.Int64((gw*32+lane)*4))
  W,X={},{}
  def load_unit(s,r):
   return[_kG(wbase+s*ustep+r*1536+l*512)for l in range(3)]
  def load_w(s):
   W[s]=[load_unit(s,r)for r in range(self.rt)]
  def decode(u):
   F,N=u[0]+u[1],u[2]
   a=[]
   for q in cutlass.range_constexpr(4):
    O=(N[q]&_Q(0x87878787))+base4
    Q=(_w_(N[q])&_Q(0x87878787))+base4
    a+=[_hy(F[2*q],O,0x5140),_hy(F[2*q],O,0x7362),_hy(F[2*q+1],Q,0x5140),_hy(F[2*q+1],Q,0x7362)]
   return a
  def mmas(r,a,xs):
   for n in cutlass.range_constexpr(self.mq):
    b=xs[n%self.xs]
    o=4*(r*self.mt+n)
    c=acc[o:o+4]
    for q in cutlass.range_constexpr(4):
     c=_y5(c,a[4*q:4*q+4],b[2*q],b[2*q+1])
    acc[o:o+4]=c
  for s in cutlass.range_constexpr(self.st):
   load_w(s)
   if cutlass.const_expr(self.cut&1):
    _f2(base4)
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  acc=[_b9(0.0)]*(4*self.mt*self.rt)
  Y=_Q(0)
  N=_Q(cute.arch.shuffle_sync(I,0))
  for s in cutlass.range_constexpr(self.ku):
   if cutlass.const_expr(self.dq==0):
    A=[decode(W[s][r])for r in range(self.rt)]
    X[s]=[self.xfrag(O,n,s,lane)for n in range(self.xs)]
    if cutlass.const_expr(s+self.st<self.ku):
     load_w(s+self.st)
     if cutlass.const_expr(self.cut&1):
      _f2(base4)
    for r in cutlass.range_constexpr(self.rt):
     A[r],Y,N=_nU(A[r],Y,N,I,s*self.rt+r)
    for r in cutlass.range_constexpr(self.rt):
     mmas(r,A[r],X[s])
   else:
    if cutlass.const_expr(self.cut&2):
     _f2(base4)
    X[s]=[self.xfrag(O,n,s,lane)for n in range(self.xs)]
    for r in cutlass.range_constexpr(self.rt):
     a=decode(W[s][r])
     if cutlass.const_expr(self.dq==2 and s+self.st<self.ku):
      W.setdefault(s+self.st,[None]*self.rt)[r]=load_unit(s+self.st,r)
      if cutlass.const_expr(self.cut&1):
       _f2(base4)
     a,Y,N=_nU(a,Y,N,I,s*self.rt+r)
     mmas(r,a,X[s])
     if cutlass.const_expr(self.dq==1 and s+self.st<self.ku):
      W.setdefault(s+self.st,[None]*self.rt)[r]=load_unit(s+self.st,r)
      if cutlass.const_expr(self.cut&1):
       _f2(base4)
   if cutlass.const_expr(s==self.ls):
    Q=aux.iterator.toint()
    F=_C3(Q+cutlass.Int64((_oL+tid*4)*4))
    q=[F[0],F[1],F[2],F[3]]
    for v in cutlass.range_constexpr(self.vr):
     q.append(_gd(Q+cutlass.Int64((_lC+tid*256+cta*self.vr+v)*4)))
     q.append(_gd(Q+cutlass.Int64((_lC+256*512+tid*256+cta*self.vr+v)*4)))
    for o in cutlass.range_constexpr(5):
     q=[a+cute.arch.shuffle_sync_bfly(a,offset=16>>o)for a in q]
    if lane==0:
     _hz(gsb+_Q(16+warp*32),q[0:4])
     _hz(gsb+_Q(16+warp*32+16),(q[4:]+[q[-1]]*3)[:4])
    if cutlass.const_expr(self.lw):
     cute.arch.barrier_arrive(barrier_id=1,number_of_threads=self.nt)
    else:
     cute.arch.sync_threads()
     if warp==0:
      self.logits(aux,tk,cta,lane,gsb)
  sb=_Q(cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16).toint())
  for r in cutlass.range_constexpr(self.rt):
   for n in cutlass.range_constexpr(self.mt):
    o=4*(r*self.mt+n)
    _hz(sb+_Q((Z*self.ni+((ag*self.rt+r)*self.mt+n)*32+lane)*16),acc[o:o+4])
 @cute.jit
 def logits(self,aux,tk,cta,lane,gsb):
  F=aux.iterator.toint()
  V=[]
  Y=[]
  for v in cutlass.range_constexpr(self.vr):
   V.append(_gd(F+cutlass.Int64((_jM+(cta*self.vr+v)*32+lane)*4)))
   Y.append(_gd(F+cutlass.Int64((_jM+8192+(cta*self.vr+v)*32+lane)*4)))
  if cutlass.const_expr(self.lw):
   cute.arch.barrier(barrier_id=1,number_of_threads=self.nt)
  t=[_dL(gsb+_Q(16+(lane&15)*32+4*j))for j in range(4+2*self.vr)]
  for o in cutlass.range_constexpr(4):
   t=[a+cute.arch.shuffle_sync_bfly(a,offset=8>>o)for a in t]
  I=cute.math.rsqrt(t[0]*_b9(1.0/8192)+_b9(_ai),fastmath=True)
  Q=cute.math.rsqrt((t[1]+I*(_b9(2.0)*t[2]+I*t[3]))*_b9(1.0/8192)+_b9(_at),fastmath=True)
  if lane==0:
   for v in cutlass.range_constexpr(self.vr):
    _ij(F+cutlass.Int64((_oK+cta*self.vr+v)*4),Q*(t[4+2*v]+I*t[5+2*v]))
   _a_(tk.iterator.toint()+cutlass.Int64(_tK*4),cutlass.Int32(self.vr))
   _hz(gsb,[I,Q,I,Q])
  for v in cutlass.range_constexpr(self.vr):
   _ij(F+cutlass.Int64((_lD+(cta*self.vr+v)*32+lane)*4),V[v]+I*Y[v])
def _x4(w,cfg):
 F=_j7(cfg)
 n,k=F.n,F.k
 assert tuple(w.shape)==(n,k)
 aw=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 v=aw.view(n//16,2,8,k//64,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(n//16,k//64,32,32)
 aj=(v>>8)&127
 ay=torch.bincount(aj.flatten(),minlength=128)
 V=int(torch.stack([ay[b:b+8].sum()for b in range(121)]).argmax())
 d=aj-V
 Z=(d>=0)&(d<8)
 f=(torch.where(Z,d,torch.zeros_like(d))|(((v>>15)&1)<<7)).long().view(n//16,k//64,32,4,2,4)
 sh=torch.arange(4,device=w.device).long()*8
 aF,aq=(f[...,0,:]<<sh).sum(-1),(f[...,1,:]<<sh).sum(-1)
 O=(aF|(((aq>>4)|(aq<<28))&0xFFFFFFFF)).to(torch.int64)
 O=torch.where(O>=2**31,O-2**32,O).to(torch.int32).contiguous().view(torch.uint8)
 lo=(v&255).to(torch.uint8)
 ap=torch.stack([lo[...,:16],lo[...,16:],O.view(n//16,k//64,32,16)],dim=2).reshape(n//16,k//64,1536)
 aH=torch.arange(F.ku,device=w.device).view(F.ku,1,1)
 gw=torch.arange(F.g,device=w.device).view(1,F.g,1)
 aG=torch.arange(F.rt,device=w.device).view(1,1,F.rt)
 aC,al=gw//F.nw,gw%F.nw
 an=(aC*F.wr+al%F.wr)*F.rt+aG
 ch=(al//F.wr)*F.ku+aH
 au=(F.ku,F.g,F.rt)
 ak=ap[an.expand(au).reshape(-1),ch.expand(au).reshape(-1)].contiguous().view(-1)
 Q=torch.full((F.g,_l),-1,dtype=torch.int64,device=w.device)
 er,ec,el,ev=(~Z).nonzero().unbind(1)
 if er.numel():
  I=(er//F.vr)*F.nw+(ec//F.ku)*F.wr+(er%F.vr)//F.rt
  Y=(ec%F.ku)*F.rt+er%F.rt
  N=torch.argsort(I*64+Y)
  I,Y,el,ev,x7=I[N],Y[N],el[N],ev[N],(aj[er,ec,el,ev]^V)[N]
  ae=torch.bincount(I,minlength=F.g)
  if int(ae.max())>_l:
   return None
  az=torch.arange(I.numel(),device=w.device)-(torch.cumsum(ae,0)-ae)[I]
  Q[I,az]=Y<<26|el<<21|(ev>>1)<<17|(ev&1)<<16|x7
 Q=torch.where(Q>=2**31,Q-2**32,Q).to(torch.int32).view(-1).contiguous()
 return ak,Q,V*0x01010101
def _mv(op):
 return cute.compile(op,_R(cutlass.Uint8,(op.n*op.k*3//2,)),_R(cutlass.BFloat16,(op.ntok,op.k)),_R(cutlass.BFloat16,(op.ntok,op.n)),_R(cutlass.Int32,(op.g*_l,)),cutlass.Uint32(0),_R(cutlass.Float32,(_qw,)),_R(cutlass.Int32,(_hS+2*_e*_a+4,)),cuda.CUstream(0),options=_o2)
def _w8(weight,m,cfg,cls=None):
 op=(cls or _j7)(cfg)
 if m!=op.ntok or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(op.n,op.k):
  return None
 F=_x4(weight,cfg)
 if F is None:
  return None
 I,O,N=F
 fn=_mv(op)
 cs,ce,b4=from_dlpack(I,assumed_align=16),from_dlpack(O,assumed_align=16),cutlass.Uint32(N)
 def runner(x,*ex):
  y=torch.empty((m,op.n),dtype=torch.bfloat16,device=x.device)
  fn(cs,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),ce,b4,*[from_dlpack(t,assumed_align=16)for t in ex],cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.held=(I,O)
 return runner
_kF=(1,2,1,16,2,0,0,2,4096,8192,1,1,0)
def _w9(weight,m=None,n=None,k=None):
 if(m,n,k)!=(1,_l_,_rW):
  return None
 return _w8(weight[:_l_],2,_kF)
def _pooler_m001_compile_all():
 _mv(_j7(_kF))
_nv,_wc=8192,1024
_aO,_iC=cutlass.Uint32,cutlass.Float32
@qkv_gate_m128_dsl_user_op
def _CJ(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_aO,loc,ip)
@qkv_gate_m128_dsl_user_op
def _ty(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_aO,loc,ip)
@qkv_gate_m128_dsl_user_op
def _sN(addr,ok,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip),_aO(ok).ir_value(loc=loc,ip=ip)],'{ .reg .pred p; setp.ne.u32 p, $5, 0; mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; ''mov.u32 $3, 0; @p ld.global.nc.v4.u32 {$0,$1,$2,$3}, [$4]; }','=r,=r,=r,=r,l,r',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_aO,loc,ip)
@qkv_gate_m128_dsl_user_op
def _CI(addr,*,loc=None,ip=None):
 return _aO(qkv_gate_m128_llvm.inline_asm(_aO.mlir_type,[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.nc.u32 $0, [$1];','=r,l',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _iD(key,*,loc=None,ip=None):
 _P('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; ''trap; Z${:uid}: }','r,~{memory}',_aO(key),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _AW(a,*,loc=None,ip=None):
 return _aO(_X(_aO.mlir_type,'shf.l.wrap.b32 $0, $1, $1, 4;','=r,r',a,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _j6(a,b,sel,*,loc=None,ip=None):
 return _aO(_X(_aO.mlir_type,f'prmt.b32 $0, $1, $2, {sel};','=r,r,r',a,b,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _CK(c,a,b0,b1,*,loc=None,ip=None):
 F=_X(_p(4,'f32'),'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, ''{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',*a,b0,b1,*c,loc=loc,ip=ip)
 return _q(F,4,_iC,loc,ip)
@qkv_gate_m128_dsl_user_op
def _BZ(addr,v,*,loc=None,ip=None):
 _P('st.shared.v4.f32 [$0], {$1,$2,$3,$4};','r,f,f,f,f,~{memory}',_aO(addr),*v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _tx(addr,*,loc=None,ip=None):
 return _iC(qkv_gate_m128_llvm.inline_asm(_iC.mlir_type,[_aO(addr).ir_value(loc=loc,ip=ip)],'ld.shared.f32 $0, [$1];','=f,r',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _rU(a,ep,nxt,my_e,u,*,loc=None,ip=None):
 I=qkv_gate_m128_llvm.inline_asm(_p(18),[v.ir_value(loc=loc,ip=ip)for v in(my_e,*a,ep,nxt)],_ca(u),','.join(['=r']*18+['r']+[str(i)for i in range(18)]),has_side_effects=True,loc=loc,ip=ip)
 v=_q(I,18,_aO,loc,ip)
 return v[:16],v[16],v[17]
class _h8:
 def __init__(self,cfg):
  self.mt,self.rt,self.wr,self.wk,self.st,self.minb,self.cut,self.ntok,self.n,self.k,self.dq=cfg
  self.nw=self.wr*self.wk
  self.nt=32*self.nw
  self.ku=self.k//(64*self.wk)
  self.vr=self.wr*self.rt
  self.ctas=self.n//(16*self.vr)
  assert self.n%(16*self.vr)==0 and self.k%(64*self.wk)==0
  assert self.ku*self.rt<63
  assert 8*(self.mt-1)<self.ntok<=8*self.mt
  self.g=self.ctas*self.nw
  self.ws=self.rt*1536
  self.ni=self.vr*self.mt*32
  self.smem=self.wk*self.ni*16
  self.xs=self.mt
  self.mq=self.mt
 def xfrag(self,xbase,n,s,lane):
  a=xbase+(n*8*self.k+s*64)*2
  if cutlass.const_expr(self.ntok<8*self.mt and n==self.mt-1):
   F=_aO((lane>>2)<self.ntok-8*n)
   return _sN(a,F)+_sN(a+16,F)
  return _ty(a)+_ty(a+16)
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32,stream:cuda.CUstream):
  F={'min_blocks_per_mp':self.minb}if self.minb else{}
  self.kernel(wb,x,y,esc,base4).launch(use_pdl=True,grid=(self.ctas,1,1),block=(self.nt,1,1),max_number_threads=(self.nt,1,1),smem=self.smem,stream=stream,preferred_smem_carveout=self.pv1_cv,**F)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32):
  _H()
  ae,_,_=cute.arch.thread_idx()
  aj,_,_=cute.arch.block_idx()
  Q=ae>>5
  F=ae&31
  ay=Q%self.wr
  am=Q//self.wr
  gw=aj*self.nw+Q
  ustep=self.g*self.ws
  wbase=wb.iterator.toint()+cutlass.Int64(gw*self.ws+F*16)
  ag=F>>2
  if cutlass.const_expr(self.ntok<8):
   ag=(F>>2)%self.ntok
  Y=x.iterator.toint()+cutlass.Int64((ag*self.k+am*(self.ku*64)+(F&3)*16)*2)
  O=_CI(esc.iterator.toint()+cutlass.Int64((gw*32+F)*4))
  W,X={},{}
  def load_unit(s,r):
   return[_CJ(wbase+s*ustep+r*1536+l*512)for l in range(3)]
  def load_w(s):
   W[s]=[load_unit(s,r)for r in range(self.rt)]
  def decode(u):
   F,N=u[0]+u[1],u[2]
   a=[]
   for q in cutlass.range_constexpr(4):
    O=(N[q]&_aO(0x87878787))+base4
    Q=(_AW(N[q])&_aO(0x87878787))+base4
    a+=[_j6(F[2*q],O,0x5140),_j6(F[2*q],O,0x7362),_j6(F[2*q+1],Q,0x5140),_j6(F[2*q+1],Q,0x7362)]
   return a
  def mmas(r,a,xs):
   for n in cutlass.range_constexpr(self.mq):
    b=xs[n%self.xs]
    o=4*(r*self.mt+n)
    c=acc[o:o+4]
    for q in cutlass.range_constexpr(4):
     c=_CK(c,a[4*q:4*q+4],b[2*q],b[2*q+1])
    acc[o:o+4]=c
  for s in cutlass.range_constexpr(self.st):
   load_w(s)
   if cutlass.const_expr(self.cut&1):
    _iD(base4)
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  acc=[_iC(0.0)]*(4*self.mt*self.rt)
  ep=_aO(0)
  V=_aO(cute.arch.shuffle_sync(O,0))
  for s in cutlass.range_constexpr(self.ku):
   if cutlass.const_expr(self.dq==0):
    A=[decode(W[s][r])for r in range(self.rt)]
    X[s]=[self.xfrag(Y,n,s,F)for n in range(self.xs)]
    if cutlass.const_expr(s+self.st<self.ku):
     load_w(s+self.st)
     if cutlass.const_expr(self.cut&1):
      _iD(base4)
    for r in cutlass.range_constexpr(self.rt):
     A[r],ep,V=_rU(A[r],ep,V,O,s*self.rt+r)
    for r in cutlass.range_constexpr(self.rt):
     mmas(r,A[r],X[s])
   else:
    if cutlass.const_expr(self.cut&2):
     _iD(base4)
    X[s]=[self.xfrag(Y,n,s,F)for n in range(self.xs)]
    for r in cutlass.range_constexpr(self.rt):
     a=decode(W[s][r])
     if cutlass.const_expr(self.dq==2 and s+self.st<self.ku):
      W.setdefault(s+self.st,[None]*self.rt)[r]=load_unit(s+self.st,r)
      if cutlass.const_expr(self.cut&1):
       _iD(base4)
     a,ep,V=_rU(a,ep,V,O,s*self.rt+r)
     mmas(r,a,X[s])
     if cutlass.const_expr(self.dq==1 and s+self.st<self.ku):
      W.setdefault(s+self.st,[None]*self.rt)[r]=load_unit(s+self.st,r)
      if cutlass.const_expr(self.cut&1):
       _iD(base4)
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16)
  sb=_aO(sm.toint())
  for r in cutlass.range_constexpr(self.rt):
   for n in cutlass.range_constexpr(self.mt):
    o=4*(r*self.mt+n)
    _BZ(sb+_aO((am*self.ni+((ay*self.rt+r)*self.mt+n)*32+F)*16),acc[o:o+4])
  cute.arch.sync_threads()
  for i0 in cutlass.range_constexpr(0,self.ni*4,self.nt):
   i=ae+i0
   if i<self.ni*4:
    N,ak=i>>2,i&3
    Z,I=N&31,N>>5
    aq,an=I%self.mt,I//self.mt
    al=aq*8+2*(Z&3)+(ak&1)
    if al<self.ntok:
     v=_tx(sb+_aO(i*4))
     for p in cutlass.range_constexpr(1,self.wk):
      v=v+_tx(sb+_aO((p*self.ni*4+i)*4))
     ax=(aj*self.vr+an)*16+(Z>>2)+8*(ak>>1)
     _c3(y.iterator.toint()+cutlass.Int64((al*self.n+ax)*2),v)
def _BY(w,cfg):
 F=_h8(cfg)
 n,k=F.n,F.k
 assert tuple(w.shape)==(n,k)
 aw=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 v=aw.view(n//16,2,8,k//64,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(n//16,k//64,32,32)
 aj=(v>>8)&127
 ay=torch.bincount(aj.flatten(),minlength=128)
 V=int(torch.stack([ay[b:b+8].sum()for b in range(121)]).argmax())
 d=aj-V
 Z=(d>=0)&(d<8)
 f=(torch.where(Z,d,torch.zeros_like(d))|(((v>>15)&1)<<7)).long().view(n//16,k//64,32,4,2,4)
 sh=torch.arange(4,device=w.device).long()*8
 aF,aq=(f[...,0,:]<<sh).sum(-1),(f[...,1,:]<<sh).sum(-1)
 O=(aF|(((aq>>4)|(aq<<28))&0xFFFFFFFF)).to(torch.int64)
 O=torch.where(O>=2**31,O-2**32,O).to(torch.int32).contiguous().view(torch.uint8)
 lo=(v&255).to(torch.uint8)
 ap=torch.stack([lo[...,:16],lo[...,16:],O.view(n//16,k//64,32,16)],dim=2).reshape(n//16,k//64,1536)
 aH=torch.arange(F.ku,device=w.device).view(F.ku,1,1)
 gw=torch.arange(F.g,device=w.device).view(1,F.g,1)
 aG=torch.arange(F.rt,device=w.device).view(1,1,F.rt)
 aC,al=gw//F.nw,gw%F.nw
 an=(aC*F.wr+al%F.wr)*F.rt+aG
 ch=(al//F.wr)*F.ku+aH
 au=(F.ku,F.g,F.rt)
 ak=ap[an.expand(au).reshape(-1),ch.expand(au).reshape(-1)].contiguous().view(-1)
 Q=torch.full((F.g,_l),-1,dtype=torch.int64,device=w.device)
 er,ec,el,ev=(~Z).nonzero().unbind(1)
 if er.numel():
  I=(er//F.vr)*F.nw+(ec//F.ku)*F.wr+(er%F.vr)//F.rt
  Y=(ec%F.ku)*F.rt+er%F.rt
  N=torch.argsort(I*64+Y)
  I,Y,el,ev,x7=I[N],Y[N],el[N],ev[N],(aj[er,ec,el,ev]^V)[N]
  ae=torch.bincount(I,minlength=F.g)
  if int(ae.max())>_l:
   return None
  az=torch.arange(I.numel(),device=w.device)-(torch.cumsum(ae,0)-ae)[I]
  Q[I,az]=Y<<26|el<<21|(ev>>1)<<17|(ev&1)<<16|x7
 Q=torch.where(Q>=2**31,Q-2**32,Q).to(torch.int32).view(-1).contiguous()
 return ak,Q,V*0x01010101
def _rT(weight,m,cfg,cls=None):
 op=(cls or _h8)(cfg)
 if m!=op.ntok or weight.dtype!=torch.bfloat16 or tuple(weight.shape)!=(op.n,op.k):
  return None
 F=_BY(weight,cfg)
 if F is None:
  return None
 I,O,N=F
 fn=_e1(op)
 cs,ce,b4=from_dlpack(I,assumed_align=16),from_dlpack(O,assumed_align=16),cutlass.Uint32(N)
 def runner(x):
  y=torch.empty((m,op.n),dtype=torch.bfloat16,device=x.device)
  fn(cs,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),ce,b4,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.held=(I,O)
 return runner
_iB=(1,1,1,8,2,4,0,8,8192,1024,1)
def _AV(weight,m=None,n=None,k=None):
 if(m,n,k)!=(8,_nv,_wc):
  return None
 return _rT(weight[:_nv],8,_iB)
def _o_m008s_compile_all():
 _e1(_h8(_iB))
 _e1(_xN(_iB))
_E,_cB=cutlass.Uint32,cutlass.Float32
@qkv_gate_m128_dsl_user_op
def _ec(addr,n,l1,*,loc=None,ip=None):
 F=''if l1 else'.L1::no_allocate'
 I=','.join(f'${i}'for i in range(n))
 N=qkv_gate_m128_llvm.inline_asm(_p(n),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],f'ld.global.nc{F}.v{n}.u32 {{{I}}}, [${n}];',','.join(['=r']*n)+',l',has_side_effects=True,loc=loc,ip=ip)
 return _q(N,n,_E,loc,ip)
@qkv_gate_m128_dsl_user_op
def _ka(hw,lw,e0x2,sel,*,loc=None,ip=None):
 F=_X(_p(2),'{ .reg .b32 m, h, y, x, g, k; and.b32 m, $2, 0x87FF87FF; add.u32 h, m, $4; 'f'prmt.b32 y, $3, $3, {sel:#x}; mov.b32 k, 0x7F807F80; lop3.b32 x, h, y, k, 0xE4; ''shr.u32 g, $2, 4; and.b32 g, g, 0x07800780; add.u32 x, x, g; add.u32 $1, x, 0xF47FF480; ''mov.b32 $0, h; }','=r,=r,r,r,r',hw,lw,e0x2,loc=loc,ip=ip)
 return _q(F,2,_E,loc,ip)
def _k8():
 s=['{','.reg .pred p, q;','.reg .b32 el, ev, wn, ln, msk, i, loc, val, t, rg, sh, xh, xl;','mov.b32 el, $32;','mov.b32 ev, $33;','mov.b32 wn, $34;','mov.u32 ln, %laneid;','shr.u32 t, el, 10;','setp.eq.u32 p, t, wn;','vote.sync.ballot.b32 msk, p, -1;','L${:uid}:','setp.eq.u32 p, msk, 0;','@p bra D${:uid};','brev.b32 t, msk;','clz.b32 i, t;','shfl.sync.idx.b32 loc, el, i, 31, -1;','shfl.sync.idx.b32 val, ev, i, 31, -1;','sub.u32 t, msk, 1;','and.b32 msk, msk, t;','bfe.u32 t, loc, 5, 5;','setp.eq.u32 q, t, ln;','bfe.u32 rg, loc, 1, 4;','and.b32 sh, loc, 1;','shl.b32 sh, sh, 4;','and.b32 xh, val, 65535;','shl.b32 xh, xh, sh;','shr.u32 xl, val, 16;','shl.b32 xl, xl, sh;','selp.b32 xh, xh, 0, q;','selp.b32 xl, xl, 0, q;']
 for r in range(16):
  s+=[f'setp.eq.u32 p, rg, {r};',f'@p xor.b32 ${r}, ${r}, xh;',f'@p xor.b32 ${r + 16}, ${r + 16}, xl;']
 s+=['bra L${:uid};','D${:uid}:','}']
 return'\n'.join(s)
@qkv_gate_m128_dsl_user_op
def _wl(h,l,eloc,eval_,warp,*,loc=None,ip=None):
 I=qkv_gate_m128_llvm.inline_asm(_p(32),[v.ir_value(loc=loc,ip=ip)for v in(eloc,eval_,warp,*h,*l)],_k8(),','.join(['=r']*32+['r']*3+[str(i)for i in range(32)]),has_side_effects=True,loc=loc,ip=ip)
 v=_q(I,32,_E,loc,ip)
 return v[:16],v[16:]
@qkv_gate_m128_dsl_user_op
def _cC(c,a,b0,b1,*,loc=None,ip=None):
 F=_X(_p(4,'f32'),'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, ''{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',*a,b0,b1,*c,loc=loc,ip=ip)
 return _q(F,4,_cB,loc,ip)
@qkv_gate_m128_dsl_user_op
def _nZ(a,b,p,*,loc=None,ip=None):
 return _cB(_X(_cB.mlir_type,'{ .reg .pred p; setp.ne.u32 p, $3, 0; selp.f32 $0, $1, $2, p; }','=f,f,f,r',a,b,_E(p),loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _b0(addr,v,*,loc=None,ip=None):
 _P('st.shared.f32 [$0], $1;','r,f,~{memory}',_E(addr),v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _eb(addr,*,loc=None,ip=None):
 return _cB(qkv_gate_m128_llvm.inline_asm(_cB.mlir_type,[_E(addr).ir_value(loc=loc,ip=ip)],'ld.shared.f32 $0, [$1];','=f,r',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _gQ(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4,'f32'),[_E(addr).ir_value(loc=loc,ip=ip)],'ld.shared.v4.f32 {$0,$1,$2,$3}, [$4];','=f,=f,=f,=f,r',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_cB,loc,ip)
@qkv_gate_m128_dsl_user_op
def _gR(addr,v,*,loc=None,ip=None):
 _P('red.global.add.v4.f32 [$0], {$1,$2,$3,$4};','l,f,f,f,f,~{memory}',cutlass.Int64(addr),*v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _cD(addr,v,*,loc=None,ip=None):
 _P('st.global.f32 [$0], $1;','l,f,~{memory}',cutlass.Int64(addr),v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _gj(addr,*,loc=None,ip=None):
 _P('{ .reg .f32 z; mov.f32 z, 0f00000000; st.global.v4.f32 [$0], {z,z,z,z}; }','l,~{memory}',cutlass.Int64(addr),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _x_(key,*,loc=None,ip=None):
 _P('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; ''trap; Z${:uid}: }','r,~{memory}',_E(key),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _aI(code,*,loc=None,ip=None):
 _P(code,'~{memory}',loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _gP(addr,*,loc=None,ip=None):
 _P('red.global.add.u32 [$0], 1;','l,~{memory}',cutlass.Int64(addr),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _e2(arrive,zeroed,shift,*,loc=None,ip=None):
 _P(f'{{ .reg .pred p; .reg .b32 o, g, v, d; atom.global.add.u32 o, [$0], 1; shr.u32 g, o, {shift}; ''S${:uid}: ld.acquire.gpu.global.u32 v, [$1]; sub.s32 d, v, g; setp.le.s32 p, d, 0; @p bra S${:uid}; }','l,l,~{memory}',cutlass.Int64(arrive),cutlass.Int64(zeroed),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _n0(addr,v,*,loc=None,ip=None):
 _P('st.shared.u32 [$0], $1;','r,r,~{memory}',_E(addr),_E(v),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _ic(addr,*,loc=None,ip=None):
 return _E(qkv_gate_m128_llvm.inline_asm(_E.mlir_type,[_E(addr).ir_value(loc=loc,ip=ip)],'{ .reg .pred p; .reg .b32 o, l; bar.warp.sync -1; mov.u32 l, %laneid; mov.u32 o, 0; setp.eq.u32 p, l, 0; ''@p atom.acq_rel.cta.shared::cta.add.u32 o, [$1], 1; shfl.sync.idx.b32 $0, o, 0, 31, -1; bar.warp.sync -1; }','=r,r,~{memory}',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _k6(addr,count,*,loc=None,ip=None):
 _P(f'mbarrier.init.shared::cta.b64 [$0], {count};','r,~{memory}',_E(addr),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _kb(addr,*,loc=None,ip=None):
 _P('mbarrier.arrive.release.cta.shared::cta.b64 _, [$0];','r,~{memory}',_E(addr),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _k7(addr,*,loc=None,ip=None):
 _P('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [$0], 0; ''@!p bra W${:uid}; }','r,~{memory}',_E(addr),loc=loc,ip=ip)
def _kn(j):
 s=['{','.reg .pred p, q;','.reg .b32 el, ev, wn, ln, msk, i, loc, val, t, rg, sh, xh, xl;','mov.b32 el, $8;','mov.b32 ev, $9;','mov.b32 wn, $10;','mov.u32 ln, %laneid;','shr.u32 t, el, 10;','setp.eq.u32 p, t, wn;','bfe.u32 t, el, 3, 2;',f'setp.eq.and.u32 p, t, {j}, p;','vote.sync.ballot.b32 msk, p, -1;','L${:uid}:','setp.eq.u32 p, msk, 0;','@p bra D${:uid};','brev.b32 t, msk;','clz.b32 i, t;','shfl.sync.idx.b32 loc, el, i, 31, -1;','shfl.sync.idx.b32 val, ev, i, 31, -1;','sub.u32 t, msk, 1;','and.b32 msk, msk, t;','bfe.u32 t, loc, 5, 5;','setp.eq.u32 q, t, ln;','bfe.u32 rg, loc, 1, 2;','and.b32 sh, loc, 1;','shl.b32 sh, sh, 4;','and.b32 xh, val, 65535;','shl.b32 xh, xh, sh;','shr.u32 xl, val, 16;','shl.b32 xl, xl, sh;','selp.b32 xh, xh, 0, q;','selp.b32 xl, xl, 0, q;']
 for r in range(4):
  s+=[f'setp.eq.u32 p, rg, {r};',f'@p xor.b32 ${r}, ${r}, xh;',f'@p xor.b32 ${r + 4}, ${r + 4}, xl;']
 s+=['bra L${:uid};','D${:uid}:','}']
 return'\n'.join(s)
@qkv_gate_m128_dsl_user_op
def _mx(h,l,eloc,eval_,warp,j,*,loc=None,ip=None):
 I=qkv_gate_m128_llvm.inline_asm(_p(8),[v.ir_value(loc=loc,ip=ip)for v in(eloc,eval_,warp,*h,*l)],_kn(j),','.join(['=r']*8+['r']*3+[str(i)for i in range(8)]),has_side_effects=True,loc=loc,ip=ip)
 v=_q(I,8,_E,loc,ip)
 return v[:4],v[4:]
def _bv(vs):
 while len(vs)>1:
  vs=[[a+b for a,b in zip(vs[i],vs[i+1])]for i in range(0,len(vs)-1,2)]+vs[len(vs)-len(vs)%2:]
 return vs[0]
def _fi(op,sb,y,rb,lane,sets=None):
 I=lane>>3
 for N,i in sets or[(a,b)for a in range(op.rr)for b in range(op.mt)]:
  F=(lane&7)+8*i
  v=_bv([_gQ(sb+_E((((N*op.nwk+O)*8*op.mt+F)*20+4*I)*4))for O in range(op.nwk)])
  _gR(y.iterator.toint()+cutlass.Int64((F*256+(rb+N)*16+4*I)*4),v)
 return v
class _qc:
 def __init__(self,cfg):
  cfg=tuple(cfg)+(1,0,0,0,1)[len(cfg)-4:]
  self.mode,self.mt,self.fmt,self.split,self.na,self.pj,self.ep,self.zh,self.rr=cfg
  assert self.fmt in(3,4)and(self.mode==0 or(self.mt,self.split,self.zh,self.rr)==(1,1,0,1))
  assert self.rr in(1,2,4)and(self.rr==1 or self.ep in(1,2,4))
  assert self.na in(1,2,4)and(self.pj==0 or self.fmt==3)and self.ep in(0,1,2,3,4)and self.zh in(0,1)
  self.m=8*self.mt if self.mode==0 else 1
  self.nld=8 if self.fmt==4 else 6
  if self.mode==0:
   self.nwk=8192//(64*self.split)
   self.nw=self.rr*self.nwk
   self.ctas=16//self.rr*self.split
   self.nt=32*(self.nw+1)
   self.nar=self.nw+1
   assert self.split==1<<(self.split.bit_length()-1)and self.nw>=1
   self.shift=(self.ctas if self.zh else self.split).bit_length()-1
   self.part=self.nw*8*self.mt*20*4
  else:
   self.nw,self.ctas,self.nt,self.nar,self.part=16,128,512,16,16*8
   self.nwk=self.nw
  self.grid=self.ctas+self.zh
  self.smem=self.part+16
  self.wbytes=self.ctas*self.nw*self.nld*512
 @cute.jit
 def __call__(self,wb:cute.Tensor,esc:cute.Tensor,x:cute.Tensor,y:cute.Tensor,cnt:cute.Tensor,e0x2:cutlass.Uint32,stream:cuda.CUstream):
  self.kernel(wb,esc,x,y,cnt,e0x2).launch(use_pdl=True,grid=(self.grid,1,1),block=(self.nt,1,1),max_number_threads=(self.nt,1,1),smem=self.smem,stream=stream)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,esc:cute.Tensor,x:cute.Tensor,y:cute.Tensor,cnt:cute.Tensor,e0x2:cutlass.Uint32):
  _H()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  N,_,_=cute.arch.thread_idx()
  ae,_,_=cute.arch.block_idx()
  I=N>>5
  F=N&31
  g=F>>2
  t=F&3
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16)
  V=_E(sm.toint())
  Y=V+_E(self.part)
  cr=ae//self.split
  rb=cr*self.rr
  ks=ae%self.split
  if ae<self.ctas:
   if I<self.nw:
    if cutlass.const_expr(self.mode==1 and self.ep==1):
     if N==0:
      _n0(Y,_E(0))
    if cutlass.const_expr(self.mode==1 and self.ep==2):
     if N==0:
      _k6(Y,self.nw-1)
    ev=None
    if cutlass.const_expr(self.fmt==3):
     ev=_ec(esc.iterator.toint()+cutlass.Int64((ae*_l+F)*8),2,True)
    ub=wb.iterator.toint()+cutlass.Int64(((ae*self.nw+I)*self.nld*32+F)*16)
    R=[_ec(ub+l*512,4,False)for l in range(self.nld)]
    X=[]
    if cutlass.const_expr(self.mode==0):
     xb=x.iterator.toint()+cutlass.Int64((g*8192+ks*(self.nwk*64)+(I%self.nwk)*64+16*t)*2)
     for n in cutlass.range_constexpr(self.mt):
      X.append(_ec(xb+n*8*8192*2,4,True)+_ec(xb+n*8*8192*2+16,4,True))
    else:
     xb=x.iterator.toint()+cutlass.Int64((I*512+64*g+16*t)*2)
     X.append(_ec(xb,4,True)+_ec(xb+16,4,True))
    _x_(e0x2)
    if cutlass.const_expr(self.ep in(1,2,3)):
     _aI(f'bar.sync 1, {self.nt};')
    O=[[[_cB(0.0)]*4 for _ in range(self.na)]for _ in range(self.mt)]
    if cutlass.const_expr(self.fmt==4):
     H=R[0]+R[2]+R[4]+R[6]
     L=R[1]+R[3]+R[5]+R[7]
     for j in cutlass.range_constexpr(4):
      for n in cutlass.range_constexpr(self.mt):
       a=j%self.na
       O[n][a]=_cC(O[n][a],H[4*j:4*j+4],X[n][2*j],X[n][2*j+1])
       O[n][a]=_cC(O[n][a],L[4*j:4*j+4],X[n][2*j],X[n][2*j+1])
    else:
     hc=R[0]+R[1]+R[3]+R[4]
     lb=R[2]+R[5]
     if cutlass.const_expr(self.pj==1):
      for j in cutlass.range_constexpr(4):
       Hj,Lj=[],[]
       for q in cutlass.range_constexpr(4):
        h,l=_ka(hc[4*j+q],lb[2*j+q//2],e0x2,0x1100 if q%2==0 else 0x3322)
        Hj.append(h)
        Lj.append(l)
       Hj,Lj=_mx(Hj,Lj,ev[0],ev[1],_E(I),j)
       for n in cutlass.range_constexpr(self.mt):
        a=j%self.na
        O[n][a]=_cC(O[n][a],Hj,X[n][2*j],X[n][2*j+1])
        O[n][a]=_cC(O[n][a],Lj,X[n][2*j],X[n][2*j+1])
     else:
      H,L=[],[]
      for i in cutlass.range_constexpr(16):
       j,q=i//4,i%4
       h,l=_ka(hc[i],lb[2*j+q//2],e0x2,0x1100 if q%2==0 else 0x3322)
       H.append(h)
       L.append(l)
      H,L=_wl(H,L,ev[0],ev[1],_E(I))
      for j in cutlass.range_constexpr(4):
       for n in cutlass.range_constexpr(self.mt):
        a=j%self.na
        O[n][a]=_cC(O[n][a],H[4*j:4*j+4],X[n][2*j],X[n][2*j+1])
        O[n][a]=_cC(O[n][a],L[4*j:4*j+4],X[n][2*j],X[n][2*j+1])
    ag=[_bv(O[n])for n in range(self.mt)]
    if cutlass.const_expr(self.mode==0):
     for n in cutlass.range_constexpr(self.mt):
      o=((I*8*self.mt+8*n+2*t)*20+g)*4
      _b0(V+_E(o),ag[n][0])
      _b0(V+_E(o+80),ag[n][1])
      _b0(V+_E(o+32),ag[n][2])
      _b0(V+_E(o+112),ag[n][3])
     if cutlass.const_expr(self.ep==2):
      _aI('bar.warp.sync -1;')
      if F==0:
       _kb(Y)
     if cutlass.const_expr(self.ep==1):
      aE=_ic(Y)
      if aE==self.nar-1:
       vc=_fi(self,V,y,rb,F)
    else:
     aA=_E(g&1)
     v0=_nZ(ag[0][1],ag[0][0],aA)
     v1=_nZ(ag[0][3],ag[0][2],aA)
     for oi in cutlass.range_constexpr(3):
      v0=v0+cute.arch.shuffle_sync_bfly(v0,offset=(4,9,18)[oi])
      v1=v1+cute.arch.shuffle_sync_bfly(v1,offset=(4,9,18)[oi])
     if F==0:
      _b0(V+_E(I*8),v0)
      _b0(V+_E(I*8+4),v1)
     if cutlass.const_expr(self.ep==2):
      _aI('bar.warp.sync -1;')
      if I!=0:
       if F==0:
        _kb(Y)
      else:
       _k7(Y)
       if F<2:
        s2=_bv([[_eb(V+_E(w*8+F*4))]for w in range(self.nw)])[0]
        _cD(y.iterator.toint()+cutlass.Int64((2*ae+F)*4),s2)
     if cutlass.const_expr(self.ep==1):
      aD=_ic(Y)
      if aD==self.nar-1:
       if F<2:
        s1=_bv([[_eb(V+_E(w*8+F*4))]for w in range(self.nw)])[0]
        _cD(y.iterator.toint()+cutlass.Int64((2*ae+F)*4),s1)
   else:
    if cutlass.const_expr(self.mode==0):
     if cutlass.const_expr(self.ep==1):
      if F==0:
       _n0(Y,_E(0))
     if cutlass.const_expr(self.ep==2):
      if F==0:
       _k6(Y,self.nw)
     if cutlass.const_expr(self.zh==0):
      if ks==0:
       for e0 in cutlass.range_constexpr(0,self.m*4*self.rr,32):
        e=F+e0
        _gj(y.iterator.toint()+cutlass.Int64(((e//(4*self.rr))*256+rb*16+4*(e%(4*self.rr)))*4))
     if cutlass.const_expr(self.ep in(1,2,3)):
      _aI('bar.warp.sync -1;')
      _aI(f'bar.arrive 1, {self.nt};')
     if cutlass.const_expr(self.zh==0):
      ca=cnt.iterator.toint()+cutlass.Int64(cr*32)
      if ks==0:
       _aI('fence.acq_rel.gpu;')
       _aI('bar.warp.sync -1;')
       if F==0:
        _gP(ca+4)
      if F==0:
       _e2(ca,ca+4,self.shift)
     else:
      if F==0:
       _e2(cnt.iterator.toint(),cnt.iterator.toint()+cutlass.Int64(128),self.shift)
     _aI('bar.warp.sync -1;')
     if cutlass.const_expr(self.ep==2):
      _k7(Y)
      vq=_fi(self,V,y,rb,F)
     if cutlass.const_expr(self.ep==1):
      aF=_ic(Y)
      if aF==self.nar-1:
       vp=_fi(self,V,y,rb,F)
   if cutlass.const_expr(self.ep==4):
    cute.arch.sync_threads()
    if cutlass.const_expr(self.mode==0):
     if I<self.rr*self.mt:
      v4=_fi(self,V,y,rb,F,[(I//self.mt,I%self.mt)])
    else:
     if N<2:
      s4=_bv([[_eb(V+_E(w*8+N*4))]for w in range(self.nw)])[0]
      _cD(y.iterator.toint()+cutlass.Int64((2*ae+N)*4),s4)
   if cutlass.const_expr(self.ep==0 or self.ep==3):
    cute.arch.sync_threads()
    if cutlass.const_expr(self.mode==0):
     if N<32*self.mt:
      an=N>>2
      rq=N&3
      v=_gQ(V+_E((an*20+4*rq)*4))
      for w in cutlass.range_constexpr(1,self.nw):
       u=_gQ(V+_E(((w*8*self.mt+an)*20+4*rq)*4))
       v=[v[i]+u[i]for i in range(4)]
      _gR(y.iterator.toint()+cutlass.Int64((an*256+rb*16+4*rq)*4),v)
    else:
     if N<2:
      v=_eb(V+_E(N*4))
      for w in cutlass.range_constexpr(1,self.nw):
       v=v+_eb(V+_E(w*8+N*4))
      _cD(y.iterator.toint()+cutlass.Int64((2*ae+N)*4),v)
  else:
   if cutlass.const_expr(self.zh==1):
    for e0 in cutlass.range_constexpr(0,self.m*64,self.nt):
     if N+e0<self.m*64:
      _gj(y.iterator.toint()+cutlass.Int64((N+e0)*16))
    _aI('fence.acq_rel.gpu;')
    cute.arch.sync_threads()
    if N==0:
     _gP(cnt.iterator.toint()+cutlass.Int64(128))
def _uL(w):
 F=w.to(torch.bfloat16)
 I=(w-F.float()).to(torch.bfloat16)
 return F.view(torch.int16).long()&0xFFFF,I.view(torch.int16).long()&0xFFFF
def _wk(op,dev):
 a=lambda n,d:torch.arange(n,device=dev).view([n if i==d else 1 for i in range(5)])
 c,w,Q,i,e=a(op.ctas,0),a(op.nw,1),a(32,2),a(16,3),a(2,4)
 g,t,j,q=Q//4,Q%4,i//4,i%4
 O=16*t+4*j+2*(q>>1)+e
 if op.mode==0:
  F=((c//op.split)*op.rr+w//op.nwk)*16+g+8*(q&1)
  k=(c%op.split)*(op.nwk*64)+(w%op.nwk)*64+O
 else:
  F=2*c+(q&1)
  k=w*512+64*g+O
 I=(op.ctas,op.nw,32,16,2)
 return F.expand(I),k.expand(I)
def _iY(v):
 u=v[...,0]|v[...,1]<<16
 return torch.where(u>=2**31,u-2**32,u).to(torch.int32)
def _vt(h,l):
 F,Q=(h>>7)&0xFF,(l>>7)&0xFF
 N=F-Q
 I=(F>=1)&(F<=254)&(Q>=1)&(Q<=254)&(N>=8)&(N<=23)
 if not bool(I.any()):
  return None
 cum=torch.cumsum(torch.bincount(F[I],minlength=256),0).cpu()
 O=max(range(9,240),key=lambda b:int(cum[b+15]-cum[b-1]))
 I&=(F>=O)&(F<=O+15)
 V=torch.where(I,(h&0x8000)|((23-N)<<11)|((F-O)<<7)|(h&0x7F),15<<11)
 Y=torch.where(I,((l>>8)&0x80)|(l&0x7F),0)
 return O,V,Y,~I
def _tX(hc,lb,e0):
 F=((hc&0x87FF)+(e0<<7))&0xFFFF
 I=(((F&0x7F80)|(lb&0x80)<<8|(lb&0x7F))+((hc>>4)&0x0780)-2944)&0xFFFF
 return F,I
def _jm(weight,op):
 Y=weight.device
 h,l=_uL(weight.contiguous())
 I,k=_wk(op,Y)
 C,W=op.ctas,op.nw
 F=torch.full((C,_l,2),0,dtype=torch.int64,device=Y)
 F[...,0]=-1
 if op.fmt==4:
  hr,lr=_iY(h[I,k]).view(C,W,32,4,4),_iY(l[I,k]).view(C,W,32,4,4)
  s=torch.stack((hr,lr),dim=4).permute(0,1,3,4,2,5)
  O=s.contiguous().view(torch.uint8).view(-1)
  e0=0
 else:
  ak=_vt(h,l)
  if ak is None:
   return None
  e0,hc,lb,ax=ak
  hb=_iY(hc[I,k]).view(C,W,32,4,4).contiguous().view(torch.uint8).view(C,W,32,4,16)
  Q=lb[I,k].to(torch.uint8).view(C,W,32,4,8)
  ld=[hb[...,0,:],hb[...,1,:],torch.cat((Q[...,0,:],Q[...,1,:]),-1),hb[...,2,:],hb[...,3,:],torch.cat((Q[...,2,:],Q[...,3,:]),-1)]
  O=torch.stack(ld,dim=2).contiguous().view(-1)
  eb=ax[I,k]
  N,ew,Z,ei,ee=eb.nonzero().unbind(1)
  if N.numel():
   V=torch.bincount(N,minlength=C)
   if int(V.max())>_l:
    return None
   r_,k_=I[N,ew,Z,ei,ee],k[N,ew,Z,ei,ee]
   hd,aA=_tX(hc[r_,k_],lb[r_,k_],e0)
   ae=torch.arange(N.numel(),device=Y)-(torch.cumsum(V,0)-V)[N]
   F[N,ae,0]=ew<<10|Z<<5|ei<<1|ee
   F[N,ae,1]=(h[r_,k_]^hd)|(l[r_,k_]^aA)<<16
 F=torch.where(F>=2**31,F-2**32,F).to(torch.int32).view(-1).contiguous()
 return O,F,e0*0x00800080
def _dS(op):
 return cute.compile(op,_R(cutlass.Uint8,(op.wbytes,)),_R(cutlass.Int32,(op.ctas*_l*2,)),_R(cutlass.BFloat16,(op.m,8192)),_R(cutlass.Float32,(op.m,256)),_R(cutlass.Int32,(16*8,)),cutlass.Uint32(0),cuda.CUstream(0))
def _wi(weight,m,cfg,cls=None):
 V=(cls or _qc)(cfg)
 if m!=V.m or weight.dtype!=torch.float32 or tuple(weight.shape)!=(256,8192)or not weight.is_cuda:
  return None
 F=_jm(weight,V)
 if F is None:
  return None
 I,O,Q=F
 N=torch.zeros(16*8,dtype=torch.int32,device=weight.device)
 fn=_dS(V)
 cs,ce,cc=(from_dlpack(v,assumed_align=16)for v in(I,O,N))
 e0=cutlass.Uint32(Q)
 def runner(x):
  y=torch.empty((m,256),dtype=torch.float32,device=x.device)
  fn(cs,ce,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),cc,e0,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.held=(I,O,N)
 return runner
_j_=(0,1,3,8,4,1,4)
def _wj(weight,m=None,n=None,k=None):
 if(m,n,k)!=(8,256,8192):
  return None
 return _wi(weight,8,_j_)
def _router_r008e_compile_all():
 _dS(_qc(_j_))
_D,_cE=cutlass.Uint32,cutlass.Float32
@qkv_gate_m128_dsl_user_op
def _ed(addr,n,l1,*,loc=None,ip=None):
 F=''if l1 else'.L1::no_allocate'
 I=','.join(f'${i}'for i in range(n))
 N=qkv_gate_m128_llvm.inline_asm(_p(n),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],f'ld.global.nc{F}.v{n}.u32 {{{I}}}, [${n}];',','.join(['=r']*n)+',l',has_side_effects=True,loc=loc,ip=ip)
 return _q(N,n,_D,loc,ip)
@qkv_gate_m128_dsl_user_op
def _o4(hw,lw,e0x2,sel,*,loc=None,ip=None):
 F=_X(_p(2),'{ .reg .b32 m, h, y, x, g, k; and.b32 m, $2, 0x87FF87FF; add.u32 h, m, $4; 'f'prmt.b32 y, $3, $3, {sel:#x}; mov.b32 k, 0x7F807F80; lop3.b32 x, h, y, k, 0xE4; ''shr.u32 g, $2, 4; and.b32 g, g, 0x07800780; add.u32 x, x, g; add.u32 $1, x, 0xF47FF480; ''mov.b32 $0, h; }','=r,=r,r,r,r',hw,lw,e0x2,loc=loc,ip=ip)
 return _q(F,2,_D,loc,ip)
@qkv_gate_m128_dsl_user_op
def _wn(h,l,eloc,eval_,warp,*,loc=None,ip=None):
 I=qkv_gate_m128_llvm.inline_asm(_p(32),[v.ir_value(loc=loc,ip=ip)for v in(eloc,eval_,warp,*h,*l)],_k8(),','.join(['=r']*32+['r']*3+[str(i)for i in range(32)]),has_side_effects=True,loc=loc,ip=ip)
 v=_q(I,32,_D,loc,ip)
 return v[:16],v[16:]
@qkv_gate_m128_dsl_user_op
def _ee(c,a,b0,b1,*,loc=None,ip=None):
 F=_X(_p(4,'f32'),'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, ''{$4,$5,$6,$7}, {$8,$9}, {$0,$1,$2,$3};','=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3',*a,b0,b1,*c,loc=loc,ip=ip)
 return _q(F,4,_cE,loc,ip)
@qkv_gate_m128_dsl_user_op
def _n1(a,b,p,*,loc=None,ip=None):
 return _cE(_X(_cE.mlir_type,'{ .reg .pred p; setp.ne.u32 p, $3, 0; selp.f32 $0, $1, $2, p; }','=f,f,f,r',a,b,_D(p),loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _ef(addr,v,*,loc=None,ip=None):
 _P('st.shared.f32 [$0], $1;','r,f,~{memory}',_D(addr),v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _fj(addr,*,loc=None,ip=None):
 return _cE(qkv_gate_m128_llvm.inline_asm(_cE.mlir_type,[_D(addr).ir_value(loc=loc,ip=ip)],'ld.shared.f32 $0, [$1];','=f,r',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _jn(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4,'f32'),[_D(addr).ir_value(loc=loc,ip=ip)],'ld.shared.v4.f32 {$0,$1,$2,$3}, [$4];','=f,=f,=f,=f,r',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_cE,loc,ip)
@qkv_gate_m128_dsl_user_op
def _ya(key,*,loc=None,ip=None):
 _P('{ .reg .pred p; .reg .b32 t; mov.u32 t, %clock; and.b32 t, t, $0; setp.eq.u32 p, t, -1; @!p bra Z${:uid}; ''trap; Z${:uid}: }','r,~{memory}',_D(key),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _n2(addr,v,*,loc=None,ip=None):
 _P('st.shared.u32 [$0], $1;','r,r,~{memory}',_D(addr),_D(v),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _id(addr,*,loc=None,ip=None):
 return _D(qkv_gate_m128_llvm.inline_asm(_D.mlir_type,[_D(addr).ir_value(loc=loc,ip=ip)],'{ .reg .pred p; .reg .b32 o, l; bar.warp.sync -1; mov.u32 l, %laneid; mov.u32 o, 0; setp.eq.u32 p, l, 0; ''@p atom.acq_rel.cta.shared::cta.add.u32 o, [$1], 1; shfl.sync.idx.b32 $0, o, 0, 31, -1; bar.warp.sync -1; }','=r,r,~{memory}',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _k9(addr,count,*,loc=None,ip=None):
 _P(f'mbarrier.init.shared::cta.b64 [$0], {count};','r,~{memory}',_D(addr),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _kd(addr,*,loc=None,ip=None):
 _P('mbarrier.arrive.release.cta.shared::cta.b64 _, [$0];','r,~{memory}',_D(addr),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _k_(addr,*,loc=None,ip=None):
 _P('{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [$0], 0; ''@!p bra W${:uid}; }','r,~{memory}',_D(addr),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _vu(h,l,eloc,eval_,warp,j,*,loc=None,ip=None):
 I=qkv_gate_m128_llvm.inline_asm(_p(8),[v.ir_value(loc=loc,ip=ip)for v in(eloc,eval_,warp,*h,*l)],_kn(j),','.join(['=r']*8+['r']*3+[str(i)for i in range(8)]),has_side_effects=True,loc=loc,ip=ip)
 v=_q(I,8,_D,loc,ip)
 return v[:4],v[4:]
def _fk(op,sb,y,rb,lane,sets=None):
 I=lane>>3
 for N,i in sets or[(a,b)for a in range(op.rr)for b in range(op.mt)]:
  F=(lane&7)+8*i
  v=_bv([_jn(sb+_D((((N*op.nwk+O)*8*op.mt+F)*20+4*I)*4))for O in range(op.nwk)])
  _gR(y.iterator.toint()+cutlass.Int64((F*256+(rb+N)*16+4*I)*4),v)
 return v
class _qd:
 pw=False
 def __init__(self,cfg):
  cfg=tuple(cfg)+(1,0,0,0,1)[len(cfg)-4:]
  self.mode,self.mt,self.fmt,self.split,self.na,self.pj,self.ep,self.zh,self.rr=cfg
  assert self.fmt in(3,4)and(self.mode==0 or(self.mt,self.split,self.zh,self.rr)==(1,1,0,1))
  assert self.rr in(1,2,4)and(self.rr==1 or self.ep in(1,2,4))
  assert self.na in(1,2,4)and(self.pj==0 or self.fmt==3)and self.ep in(0,1,2,3,4)and self.zh in(0,1)
  self.m=8*self.mt if self.mode==0 else 1
  self.nld=8 if self.fmt==4 else 6
  if self.mode==0:
   self.nwk=8192//(64*self.split)
   self.nw=self.rr*self.nwk
   self.ctas=16//self.rr*self.split
   self.nt=32*(self.nw+1)
   self.nar=self.nw+1
   assert self.split==1<<(self.split.bit_length()-1)and self.nw>=1
   self.shift=(self.ctas if self.zh else self.split).bit_length()-1
   self.part=self.nw*8*self.mt*20*4
  else:
   self.nw,self.ctas,self.nt,self.nar,self.part=16,128,512,16,16*8
   self.nwk=self.nw
  self.grid=self.ctas+self.zh
  self.smem=self.part+16
  self.wbytes=self.ctas*self.nw*self.nld*512
 @cute.jit
 def __call__(self,wb:cute.Tensor,esc:cute.Tensor,x:cute.Tensor,y:cute.Tensor,cnt:cute.Tensor,e0x2:cutlass.Uint32,stream:cuda.CUstream):
  self.kernel(wb,esc,x,y,cnt,e0x2).launch(use_pdl=True,grid=(self.grid,1,1),block=(self.nt,1,1),max_number_threads=(self.nt,1,1),smem=self.smem,stream=stream)
 @cute.kernel
 def kernel(self,wb:cute.Tensor,esc:cute.Tensor,x:cute.Tensor,y:cute.Tensor,cnt:cute.Tensor,e0x2:cutlass.Uint32):
  _H()
  if cutlass.const_expr(not self.pw):
   cute.arch.griddepcontrol_wait()
   cute.arch.griddepcontrol_launch_dependents()
  N,_,_=cute.arch.thread_idx()
  ae,_,_=cute.arch.block_idx()
  I=N>>5
  F=N&31
  g=F>>2
  t=F&3
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16)
  V=_D(sm.toint())
  Y=V+_D(self.part)
  cr=ae//self.split
  rb=cr*self.rr
  ks=ae%self.split
  if ae<self.ctas:
   if I<self.nw:
    if cutlass.const_expr(self.mode==1 and self.ep==1):
     if N==0:
      _n2(Y,_D(0))
    if cutlass.const_expr(self.mode==1 and self.ep==2):
     if N==0:
      _k9(Y,self.nw-1)
    ev=None
    if cutlass.const_expr(self.fmt==3):
     ev=_ed(esc.iterator.toint()+cutlass.Int64((ae*_l+F)*8),2,True)
    ub=wb.iterator.toint()+cutlass.Int64(((ae*self.nw+I)*self.nld*32+F)*16)
    if cutlass.const_expr(self.pw):
     R=[_od(ub+l*512,4,False)for l in range(self.nld)]
     _m5()
    else:
     R=[_ed(ub+l*512,4,False)for l in range(self.nld)]
    X=[]
    if cutlass.const_expr(self.mode==0):
     xb=x.iterator.toint()+cutlass.Int64((g*8192+ks*(self.nwk*64)+(I%self.nwk)*64+16*t)*2)
     for n in cutlass.range_constexpr(self.mt):
      if cutlass.const_expr(self.pw):
       X.append(_od(xb+n*8*8192*2,4,True)+_od(xb+n*8*8192*2+16,4,True))
      else:
       X.append(_ed(xb+n*8*8192*2,4,True)+_ed(xb+n*8*8192*2+16,4,True))
    else:
     xb=x.iterator.toint()+cutlass.Int64((I*512+64*g+16*t)*2)
     X.append(_ed(xb,4,True)+_ed(xb+16,4,True))
    _ya(e0x2)
    if cutlass.const_expr(self.ep in(1,2,3)):
     _aI(f'bar.sync 1, {self.nt};')
    O=[[[_cE(0.0)]*4 for _ in range(self.na)]for _ in range(self.mt)]
    if cutlass.const_expr(self.fmt==4):
     H=R[0]+R[2]+R[4]+R[6]
     L=R[1]+R[3]+R[5]+R[7]
     for j in cutlass.range_constexpr(4):
      for n in cutlass.range_constexpr(self.mt):
       a=j%self.na
       O[n][a]=_ee(O[n][a],H[4*j:4*j+4],X[n][2*j],X[n][2*j+1])
       O[n][a]=_ee(O[n][a],L[4*j:4*j+4],X[n][2*j],X[n][2*j+1])
    else:
     hc=R[0]+R[1]+R[3]+R[4]
     lb=R[2]+R[5]
     if cutlass.const_expr(self.pj==1):
      for j in cutlass.range_constexpr(4):
       Hj,Lj=[],[]
       for q in cutlass.range_constexpr(4):
        h,l=_o4(hc[4*j+q],lb[2*j+q//2],e0x2,0x1100 if q%2==0 else 0x3322)
        Hj.append(h)
        Lj.append(l)
       Hj,Lj=_vu(Hj,Lj,ev[0],ev[1],_D(I),j)
       for n in cutlass.range_constexpr(self.mt):
        a=j%self.na
        O[n][a]=_ee(O[n][a],Hj,X[n][2*j],X[n][2*j+1])
        O[n][a]=_ee(O[n][a],Lj,X[n][2*j],X[n][2*j+1])
     else:
      H,L=[],[]
      for i in cutlass.range_constexpr(16):
       j,q=i//4,i%4
       h,l=_o4(hc[i],lb[2*j+q//2],e0x2,0x1100 if q%2==0 else 0x3322)
       H.append(h)
       L.append(l)
      H,L=_wn(H,L,ev[0],ev[1],_D(I))
      for j in cutlass.range_constexpr(4):
       for n in cutlass.range_constexpr(self.mt):
        a=j%self.na
        O[n][a]=_ee(O[n][a],H[4*j:4*j+4],X[n][2*j],X[n][2*j+1])
        O[n][a]=_ee(O[n][a],L[4*j:4*j+4],X[n][2*j],X[n][2*j+1])
    ag=[_bv(O[n])for n in range(self.mt)]
    if cutlass.const_expr(self.mode==0):
     for n in cutlass.range_constexpr(self.mt):
      o=((I*8*self.mt+8*n+2*t)*20+g)*4
      _ef(V+_D(o),ag[n][0])
      _ef(V+_D(o+80),ag[n][1])
      _ef(V+_D(o+32),ag[n][2])
      _ef(V+_D(o+112),ag[n][3])
     if cutlass.const_expr(self.ep==2):
      _aI('bar.warp.sync -1;')
      if F==0:
       _kd(Y)
     if cutlass.const_expr(self.ep==1):
      aF=_id(Y)
      if aF==self.nar-1:
       vc=_fk(self,V,y,rb,F)
    else:
     aA=_D(g&1)
     v0=_n1(ag[0][1],ag[0][0],aA)
     v1=_n1(ag[0][3],ag[0][2],aA)
     for oi in cutlass.range_constexpr(3):
      v0=v0+cute.arch.shuffle_sync_bfly(v0,offset=(4,9,18)[oi])
      v1=v1+cute.arch.shuffle_sync_bfly(v1,offset=(4,9,18)[oi])
     if F==0:
      _ef(V+_D(I*8),v0)
      _ef(V+_D(I*8+4),v1)
     if cutlass.const_expr(self.ep==2):
      _aI('bar.warp.sync -1;')
      if I!=0:
       if F==0:
        _kd(Y)
      else:
       _k_(Y)
       if F<2:
        s2=_bv([[_fj(V+_D(w*8+F*4))]for w in range(self.nw)])[0]
        _cD(y.iterator.toint()+cutlass.Int64((2*ae+F)*4),s2)
     if cutlass.const_expr(self.ep==1):
      aE=_id(Y)
      if aE==self.nar-1:
       if F<2:
        s1=_bv([[_fj(V+_D(w*8+F*4))]for w in range(self.nw)])[0]
        _cD(y.iterator.toint()+cutlass.Int64((2*ae+F)*4),s1)
   else:
    if cutlass.const_expr(self.pw):
     _m5()
    if cutlass.const_expr(self.mode==0):
     if cutlass.const_expr(self.ep==1):
      if F==0:
       _n2(Y,_D(0))
     if cutlass.const_expr(self.ep==2):
      if F==0:
       _k9(Y,self.nw)
     if cutlass.const_expr(self.zh==0):
      if ks==0:
       for e0 in cutlass.range_constexpr(0,self.m*4*self.rr,32):
        e=F+e0
        _gj(y.iterator.toint()+cutlass.Int64(((e//(4*self.rr))*256+rb*16+4*(e%(4*self.rr)))*4))
     if cutlass.const_expr(self.ep in(1,2,3)):
      _aI('bar.warp.sync -1;')
      _aI(f'bar.arrive 1, {self.nt};')
     if cutlass.const_expr(self.zh==0):
      ca=cnt.iterator.toint()+cutlass.Int64(cr*32)
      if ks==0:
       _aI('fence.acq_rel.gpu;')
       _aI('bar.warp.sync -1;')
       if F==0:
        _gP(ca+4)
      if F==0:
       _e2(ca,ca+4,self.shift)
     else:
      if F==0:
       _e2(cnt.iterator.toint(),cnt.iterator.toint()+cutlass.Int64(128),self.shift)
     _aI('bar.warp.sync -1;')
     if cutlass.const_expr(self.ep==2):
      _k_(Y)
      vq=_fk(self,V,y,rb,F)
     if cutlass.const_expr(self.ep==1):
      aG=_id(Y)
      if aG==self.nar-1:
       vp=_fk(self,V,y,rb,F)
   if cutlass.const_expr(self.ep==4):
    cute.arch.sync_threads()
    if cutlass.const_expr(self.mode==0):
     if I<self.rr*self.mt:
      v4=_fk(self,V,y,rb,F,[(I//self.mt,I%self.mt)])
    else:
     if N<2:
      s4=_bv([[_fj(V+_D(w*8+N*4))]for w in range(self.nw)])[0]
      _cD(y.iterator.toint()+cutlass.Int64((2*ae+N)*4),s4)
   if cutlass.const_expr(self.ep==0 or self.ep==3):
    cute.arch.sync_threads()
    if cutlass.const_expr(self.mode==0):
     if N<32*self.mt:
      ap=N>>2
      rq=N&3
      v=_jn(V+_D((ap*20+4*rq)*4))
      for w in cutlass.range_constexpr(1,self.nw):
       u=_jn(V+_D(((w*8*self.mt+ap)*20+4*rq)*4))
       v=[v[i]+u[i]for i in range(4)]
      _gR(y.iterator.toint()+cutlass.Int64((ap*256+rb*16+4*rq)*4),v)
    else:
     if N<2:
      v=_fj(V+_D(N*4))
      for w in cutlass.range_constexpr(1,self.nw):
       v=v+_fj(V+_D(w*8+N*4))
      _cD(y.iterator.toint()+cutlass.Int64((2*ae+N)*4),v)
  else:
   if cutlass.const_expr(self.pw):
    _m5()
   if cutlass.const_expr(self.zh==1):
    for e0 in cutlass.range_constexpr(0,self.m*64,self.nt):
     if N+e0<self.m*64:
      _gj(y.iterator.toint()+cutlass.Int64((N+e0)*16))
    _aI('fence.acq_rel.gpu;')
    cute.arch.sync_threads()
    if N==0:
     _gP(cnt.iterator.toint()+cutlass.Int64(128))
def _nx(weight,m,cfg,cls=None):
 V=(cls or _qd)(cfg)
 if m!=V.m or weight.dtype!=torch.float32 or tuple(weight.shape)!=(256,8192)or not weight.is_cuda:
  return None
 F=_jm(weight,V)
 if F is None:
  return None
 I,O,Q=F
 N=torch.zeros(16*8,dtype=torch.int32,device=weight.device)
 fn=_dS(V)
 cs,ce,cc=(from_dlpack(v,assumed_align=16)for v in(I,O,N))
 e0=cutlass.Uint32(Q)
 def runner(x):
  y=torch.empty((m,256),dtype=torch.float32,device=x.device)
  fn(cs,ce,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),cc,e0,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y
 runner.held=(I,O,N)
 return runner
_kc=(0,2,3,8,4,1,4)
def _wm(weight,m=None,n=None,k=None):
 if(m,n,k)!=(16,256,8192):
  return None
 return _nx(weight,16,_kc,_ia)
def _router_r016e_compile_all():
 _dS(_ia(_kc))
@qkv_gate_m128_dsl_user_op
def _od(addr,n,l1,*,loc=None,ip=None):
 F=''if l1 else'.L1::no_allocate'
 I=','.join(f'${i}'for i in range(n))
 N=qkv_gate_m128_llvm.inline_asm(_p(n),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],f'ld.global{F}.v{n}.u32 {{{I}}}, [${n}];',','.join(['=r']*n)+',l',has_side_effects=True,loc=loc,ip=ip)
 return _q(N,n,_D,loc,ip)
def _m5():
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
class _ia(_qd):
 pw=True
_ke=(0,4,3,8,4,1,4)
def _wo(weight,m=None,n=None,k=None):
 if(m,n,k)!=(32,256,8192):
  return None
 return _nx(weight,32,_ke,_ia)
def _router_r032e_compile_all():
 _dS(_ia(_ke))
@qkv_gate_m128_dsl_user_op
def _s8(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.v4.u32 {$0,$1,$2,$3}, [$4];','=r,=r,=r,=r,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,_aX,loc,ip)
class _s7(_k1):
 def xfrag(self,xbase,n,s,lane):
  assert self.ntok==8*self.mt
  a=xbase+(n*8*self.k+s*64)*2
  return _s8(a)+_s8(a+16)
_n4={("unpooler",16):(2,2,1,8,2,2,0,16,8192,4096,1),("unpooler",32):(4,2,1,8,1,2,0,32,8192,4096,1)}
def _rD(layer,m):
 cfg=_n4[(layer,m)]
 def entry(weight,m=None,n=None,k=None):
  if(m,n,k)!=(cfg[7],cfg[8],cfg[9]):
   return None
  return _sP(weight[:cfg[8]],cfg[7],cfg,_s7)
 return entry
def _g16_up_compile_all():
 for F in _n4.values():
  _e1(_s7(F))
_h_={('qkv_gate',1):_vd,('o',1):_BU,('pooler',1):_w9,('unpooler',1):_vj,('router',1):_w0,('qkv_gate',8):_vp,('qkv_gate',16):_vf,('qkv_gate',32):_vg,('qkv_gate',128):_vh,('qkv_gate',256):_vi,('o',8):_AV,('o',16):_B0,('o',32):_Do,('o',128):_BR,('o',256):_BS,('pooler',8):_xb,('pooler',16):_xf,('pooler',32):_wY,('pooler',128):_wZ,('unpooler',8):_vk,('unpooler',16):_rD('unpooler',16),('unpooler',32):_rD('unpooler',32),('unpooler',128):_vm,('unpooler',256):_vn,('router',8):_wj,('router',16):_wm,('router',32):_wo,('router',128):_w4,('router',256):_w5,}
_lU={('unpooler',32):_vl,('router',32):_w3,('o',32):_BQ,('pooler',8):_wW,('pooler',16):_wX,('qkv_gate',8):_ve,('o',16):_BP,('o',1):_BN,('pooler',1):_wV,('o',8):_BO,('router',8):_w1,('router',16):_w2}
import gc
def _gv(t,dtype=cutlass.BFloat16):
 return cute.runtime.make_ptr(dtype,t.data_ptr()if t is not None else 0,cute.AddressSpace.gmem,assumed_align=16)
def _lR(x):
 return cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
@qkv_gate_m128_dsl_user_op
def _Ah(bar,nbytes,*,loc=None,ip=None):
 _P('mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [$0], $1;','r,r,~{memory}',_e0(bar,loc,ip),cutlass.Int32(nbytes),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _wa(addr,rank,*,loc=None,ip=None):
 return _P('mapa.shared::cluster.u32 $0, $1, $2;','=r,r,r',addr,rank,res=(cutlass.Uint32,),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _x0(addr,cluster,*,loc=None,ip=None):
 F='shared::cluster'if cluster else'shared'
 return _P(f'ld.{F}.v4.f32 {{$0,$1,$2,$3}}, [$8]; ld.{F}.v4.f32 {{$4,$5,$6,$7}}, [$8+16];','=f,=f,=f,=f,=f,=f,=f,=f,r,~{memory}',addr,res=(cutlass.Float32,)*8,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _wb(lo,hi,*,loc=None,ip=None):
 return _P('cvt.rn.bf16x2.f32 $0, $1, $2;','=r,f,f',hi,lo,res=(cutlass.Uint32,),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _DN(addr,r,*,loc=None,ip=None):
 _P('stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [$0], {$1, $2, $3, $4};','r,r,r,r,r,~{memory}',addr,*r,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _Dn(addr,r,*,loc=None,ip=None):
 _P('stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [$0], {$1, $2};','r,r,r,~{memory}',addr,*r,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _DM(src,dst,*,loc=None,ip=None):
 _P('{ .reg .b32 a,b,c,d; ld.shared.v4.b32 {a,b,c,d}, [$0]; st.global.v4.b32 [$1], {a,b,c,d}; }','r,l,~{memory}',src,dst.toint(loc=loc,ip=ip),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _D1(ptr,v,*,loc=None,ip=None):
 _P('{ .reg .b32 a,b,c,d; cvt.rn.bf16x2.f32 a, $2, $1; cvt.rn.bf16x2.f32 b, $4, $3; ''cvt.rn.bf16x2.f32 c, $6, $5; cvt.rn.bf16x2.f32 d, $8, $7; st.global.v4.b32 [$0], {a,b,c,d}; }','l,f,f,f,f,f,f,f,f,~{memory}',ptr.toint(loc=loc,ip=ip),*v,loc=loc,ip=ip)
class _DL:
 def __init__(self,bm,bn,s,bx=32,wn=1,bk=64):
  self.bm,self.bn,self.s,self.bx,self.wn,self.bk=bm,bn,s,bx,wn,bk
  self.wgs=bm//64*wn
  self.na=bn//wn if bn//wn<=256 else bn//2
  assert self.na<=256 and(wn==1 or self.na==bn//wn)
  self.regs=min(232,(65536-128*40)//(128*self.wgs)//8*8)
  self.ldw=bm+4
  F=(bm+bn)*bk*2
  self.stages=min((utils.get_smem_capacity_in_bytes('sm_90')-2048)//F,16)
  assert bn*(self.ldw*4 if s>1 else(bm+8)*2)<=self.stages*F
  assert bn%bx==0 and bx%8==0 and bx<=256 and bn%(8*wn)==0
 @cute.jit
 def __call__(self,wp:cute.Pointer,xp:cute.Pointer,yp:cute.Pointer,m:cutlass.Int32,n:cutlass.Int32,k:cutlass.Int32,stream:cuda.CUstream):
  V,bn,Z=self.bm,self.bn,self.bk
  bf=cutlass.BFloat16
  w=cute.make_tensor(wp,cute.make_layout((n,k),stride=(k,1)))
  x=cute.make_tensor(xp,cute.make_layout((m,k),stride=(k,1)))
  F=cute.nvgpu.warpgroup.make_smem_layout_atom(sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR,bf,64),bf)
  sa=cute.tile_to_shape(F,(V,Z,self.stages),order=(0,1,2))
  sb=cute.tile_to_shape(F,(bn,Z,self.stages),order=(0,1,2))
  op=cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
  I,ta=cute.nvgpu.cpasync.make_tiled_tma_atom(op,w,cute.slice_(sa,(None,None,0)),(V,Z))
  N,_=cute.nvgpu.cpasync.make_tiled_tma_atom(op,x,cute.tile_to_shape(F,(self.bx,64),order=(0,1)),(self.bx,64))
  Q=cute.nvgpu.warpgroup.OperandMajorMode.K
  Y=sm90_utils.make_trivial_tiled_mma(bf,bf,Q,Q,cutlass.Float32,(V//64,self.wn,1),tiler_mn=(64,self.na))
  @cute.struct
  class Storage:
   bars:cute.struct.MemRange[cutlass.Int64,self.stages*2]
   sA:cute.struct.Align[cute.struct.MemRange[bf,cute.cosize(sa)],1024]
   sB:cute.struct.Align[cute.struct.MemRange[bf,cute.cosize(sb)],1024]
  self.storage=Storage
  O=((m+bn-1)//bn,n//V,self.s)
  if cutlass.const_expr(self.s>1):
   self.kernel(I,ta,N,yp,m,n,k,Y,sa,sb).launch(use_pdl=True,grid=O,block=(128*(1+self.wgs),1,1),cluster=(1,1,self.s),min_blocks_per_mp=1,max_number_threads=[128*(1+self.wgs),1,1],stream=stream)
  else:
   self.kernel(I,ta,N,yp,m,n,k,Y,sa,sb).launch(use_pdl=True,grid=O,block=(128*(1+self.wgs),1,1),min_blocks_per_mp=1,max_number_threads=[128*(1+self.wgs),1,1],stream=stream)
 @cute.kernel
 def kernel(self,tma_a:cute.CopyAtom,mA:cute.Tensor,tma_b:cute.CopyAtom,yp:cute.Pointer,m:cutlass.Int32,n:cutlass.Int32,k:cutlass.Int32,mma:cute.TiledMma,sa:cute.ComposedLayout,sb:cute.ComposedLayout):
  _H()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  bm,bn,bk,s,aA,O=self.bm,self.bn,self.bk,self.s,self.ldw,self.bx
  al,_,_=cute.arch.thread_idx()
  aH=cute.arch.make_warp_uniform(cute.arch.warp_idx())
  bt,bw,ks=cute.arch.block_idx()
  st=cutlass.utils.SmemAllocator().allocate(self.storage)
  ax=st.bars.data_ptr()
  if aH==0:
   cute.nvgpu.cpasync.prefetch_descriptor(tma_a)
   cute.nvgpu.cpasync.prefetch_descriptor(tma_b)
  V=pipeline.PipelineTmaAsync.create(barrier_storage=ax,num_stages=self.stages,producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread,4*self.wgs),tx_count=bm*bk*2,cta_layout_vmnk=cute.make_layout((1,1,1,1)))
  sA=st.sA.get_tensor(sa.outer,swizzle=sa.inner)
  sB=st.sB.get_tensor(sb.outer,swizzle=sb.inner)
  gA=cute.local_tile(mA,(bm,bk),(bw,None))
  aZ,aY=cute.nvgpu.cpasync.tma_partition(tma_a,0,cute.make_layout(1),cute.group_modes(sA,0,2),cute.group_modes(gA,0,2))
  am=k//bk
  aL=ks*am//s
  aM=(ks+1)*am//s
  ak=bt*bn
  aj=cutlass.max(cutlass.min(bn,m-ak)+O-1,0)//O
  wg=cute.arch.make_warp_uniform(al//128)
  aR=st.sA.data_ptr()
  I=_e0(aR)
  if wg==0:
   cute.arch.setmaxregister_decrease(40)
   if aH==0:
    Q=cute.arch.lane_idx()
    aU=_cj(tma_b,ax)
    a7=st.sB.data_ptr()
    Z=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer,self.stages)
    for kt in cutlass.range(aL,aM,unroll=1):
     V.producer_acquire(Z)
     aw=V.producer_get_barrier(Z)
     if Q==0:
      _Ah(aw,aj*(O*bk*2))
     cute.copy(tma_a,aY[None,kt],aZ[None,Z.index],tma_bar_ptr=aw)
     if Q==0:
      a4=a7+Z.index*(bn*bk)
      for q in cutlass.range_constexpr(bk//64):
       for j in cutlass.range(aj,unroll=1):
        _j5(a4+(q*bn*64+j*O*64),aU,kt*bk+q*64,cutlass.min(ak+O*j,m-O),aw)
     V.producer_commit(Z)
     Z.advance()
  else:
   cute.arch.setmaxregister_increase(self.regs)
   tc=al-128
   aF=mma.get_slice(tc)
   au=mma.make_fragment_A(aF.partition_A(sA))
   aD=mma.make_fragment_B(aF.partition_B(sB))
   aq=aF.partition_C(cute.make_identity_tensor((bm,bn)))
   N=cute.make_rmem_tensor(aq.shape,cutlass.Float32)
   N.fill(0.0)
   aN=cute.size(au,mode=[2])
   rd=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer,self.stages)
   rl=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer,self.stages)
   mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE,True)
   cute.nvgpu.warpgroup.fence()
   V.consumer_wait(rd)
   for kb in cutlass.range_constexpr(aN):
    cute.gemm(mma,N,au[None,None,kb,rd.index],aD[None,None,kb,rd.index],N)
   cute.nvgpu.warpgroup.commit_group()
   rd.advance()
   for _ in cutlass.range(aL+1,aM,unroll=1):
    V.consumer_wait(rd)
    for kb in cutlass.range_constexpr(aN):
     cute.gemm(mma,N,au[None,None,kb,rd.index],aD[None,None,kb,rd.index],N)
    cute.nvgpu.warpgroup.commit_group()
    cute.nvgpu.warpgroup.wait_group(1)
    V.consumer_release(rl)
    rl.advance()
    rd.advance()
   cute.nvgpu.warpgroup.wait_group(0)
   V.consumer_release(rl)
   cute.arch.barrier(barrier_id=1,number_of_threads=128*self.wgs)
   if cutlass.const_expr(s==1):
    Q=al%32
    r0,c0=aq[0]
    aI=r0//64*64+((tc//32)%4)*16+((Q//8)%2)*8
    aG=c0//(bn//self.wn)*(bn//self.wn)
    nj=bn//self.wn//8
    for j in cutlass.range_constexpr(0,nj-1,2):
     Y=aG+8*(j+Q//16)+Q%8
     _DN(I+cutlass.Uint32((Y*(bm+8)+aI)*2),[_wb(N[4*j+2*q],N[4*j+2*q+1])for q in range(4)])
    if cutlass.const_expr(nj%2==1):
     Y=aG+8*(nj-1)+Q%8
     _Dn(I+cutlass.Uint32((Y*(bm+8)+aI)*2),[_wb(N[4*(nj-1)+2*q],N[4*(nj-1)+2*q+1])for q in range(2)])
    cute.arch.barrier(barrier_id=1,number_of_threads=128*self.wgs)
    F=bm//8
    for it in cutlass.range(tc,aj*O*F,128*self.wgs,unroll=1):
     t=it//F
     c=it%F
     ae=ak+(t//O)*O
     Y=cutlass.min(ae,m-O)+t%O
     if Y>=ae:
      _DM(I+cutlass.Uint32((t*(bm+8)+c*8)*2),yp+(Y*n+bw*bm+c*8))
   else:
    aW=cute.make_tensor(cute.recast_ptr(aR,dtype=cutlass.Float32),cute.make_layout(bn*aA))
    for i in cutlass.range_constexpr(cute.size(N)):
     r,c=aq[i]
     aW[c*aA+r]=N[i]
  if cutlass.const_expr(s>1):
   cute.arch.cluster_arrive()
   cute.arch.cluster_wait()
   if wg>0:
    tc=al-128
    t0=ks*bn//s
    t1=cutlass.min((ks+1)*bn//s,aj*O)
    F=bm//8
    for it in cutlass.range(tc,(t1-t0)*F,128*self.wgs,unroll=1):
     t=t0+it//F
     c=it%F
     ae=ak+(t//O)*O
     Y=cutlass.min(ae,m-O)+t%O
     if Y>=ae:
      aO=cutlass.Uint32((t*aA+c*8)*4)
      v=list(_x0(_wa(I+aO,cutlass.Uint32(0)),True))
      for j in cutlass.range_constexpr(1,s):
       u=_x0(_wa(I+aO,cutlass.Uint32(j)),True)
       for e in cutlass.range_constexpr(8):
        v[e]=v[e]+u[e]
      _D1(yp+(Y*n+bw*bm+c*8),v)
  if cutlass.const_expr(s>1):
   cute.arch.cluster_arrive()
   cute.arch.cluster_wait()
_o1={}
def _sI(cfg):
 if cfg not in _o1:
  p,i=_gv(None),cutlass.Int32(0)
  _o1[cfg]=cute.compile(_DL(*cfg),p,p,p,i,i,i,make_fake_stream())
 return _o1[cfg]
def _CE(weight,n,k,cfg):
 fn,w=_sI(cfg),weight[:n]
 assert n%cfg[0]==0 and k%64==0
 def runner(x):
  assert x.shape[0]>=cfg[3]
  y=torch.empty((x.shape[0],n),dtype=torch.bfloat16,device=x.device)
  fn(_gv(w),_gv(x),_gv(y),x.shape[0],n,k,_lR(x))
  return y
 runner.keep=w
 return runner
def _tt(layer,m,fam):
 if fam=="F1":
  t=2 if m<=512 else 4 if m<=1024 else 8
  fam=f"128t{t}s{2 if layer == 'pooler' and t == 2 else 1}"
 O,I=fam.split("t")
 t,I=I.split("s")
 s,_,N=I.partition("w")
 O,t,s,N=int(O),int(t),int(s),int(N or 1)
 g=32 if t==1 else 16 if O==192 else 8*N
 F=min(-(-(-(-m//t))//g)*g,(384 if O==128 and N==1 else 256 if O<192 else 192)*N)
 F=F if F<=256*N else-(-F//16)*16
 return(O,F,s,(F if F<=256 else F//2)if t>1 else 32,N)
class _D0:
 def __init__(self,op):
  self.op=op
 @cute.jit
 def __call__(self,w:cute.Tensor,xp:cute.Pointer,m:cutlass.Int32,y:cute.Tensor,stream:cuda.CUstream):
  self.op(w,cute.make_tensor(xp,cute.make_layout((m,self.op.k),stride=(self.op.k,1))),y,stream)
def _pX():
 return cute.compile(_D0(_p4(32,8192,1024)),_R(cutlass.Uint8,(8192*1024*2,)),_gv(None),cutlass.Int32(0),_R(cutlass.BFloat16,(32,8192)),make_fake_stream())
def _Af(weight):
 fn,F=_pX(),_tC(weight)
 w=from_dlpack(F,assumed_align=16)
 def runner(x):
  y=torch.empty((32,8192),dtype=torch.bfloat16,device=x.device)
  fn(w,_gv(x),x.shape[0],from_dlpack(y,assumed_align=16),_lR(x))
  return y[:x.shape[0]]
 runner.keep=F
 return runner
class _Ei(_uM):
 @cute.jit
 def __call__(self,ws:cute.Tensor,xp:cute.Pointer,m:cutlass.Int32,y:cute.Tensor,tab:cute.Tensor,pmax:cutlass.Int32,base4:cutlass.Uint32,stream:cuda.CUstream):
  N=cute.make_tensor(xp,cute.make_layout((64,m,self.k//64),stride=(1,self.k,64)))
  I=cute.make_composed_layout(cute.make_swizzle(3,4,3),0,cute.make_layout((64,16,self.ups),stride=(1,64,1024)))
  F,_=pooler_m128_cpasync.make_tiled_tma_atom(pooler_m128_cpasync.CopyBulkTensorTileG2SOp(),N,I,(64,16,self.ups))
  self.kernel(ws,F,y,tab,pmax,base4).launch(use_pdl=True,grid=(self.n//self.r,1,1),block=((self.nw+1+self.nesc)*32,1,1),smem=self.smem,stream=stream)
def _pY(graph,comp):
 n,k,N,F,Q,O,I=_lX[graph]
 return cute.compile(_Ei(16,n,k,N,F,Q,O,I,comp),_R(cutlass.Uint8,(n*k*(3 if comp else 4)//2,)),_gv(None),cutlass.Int32(0),_R(cutlass.BFloat16,(16,n)),_R(cutlass.Int32,(n//(F*N*8)*_a2*2,)),cutlass.Int32(0),cutlass.Uint32(0),make_fake_stream())
def _Ag(graph,weight):
 n,k,Y,V,ag,Z,ah=_lX[graph]
 w,r=weight.contiguous(),V*Y*8
 F=_sT(w)
 O=torch.zeros(n//r*_a2*2,dtype=torch.int32,device=w.device)
 I,N=0,0
 if F is not None:
  t,I=_wr(*F[2:],n,r)
  if I>_a2:
   F,I=None,0
  else:
   O[:t.numel()]=t.view(-1)
   N=F[1]
 Q=F[0]if F is not None else _md(w).contiguous().view(torch.uint8).view(n//8,k//64,1024)
 ws=_uN(Q,n,r,Y,V,ag,Z)
 fn=_pY(graph,F is not None)
 cws,ctab,pm,b4=from_dlpack(ws,assumed_align=16),from_dlpack(O,assumed_align=16),cutlass.Int32(I),cutlass.Uint32(N)
 def runner(x):
  y=torch.empty((16,n),dtype=torch.bfloat16,device=x.device)
  fn(cws,_gv(x),x.shape[0],from_dlpack(y,assumed_align=16),ctab,pm,b4,_lR(x))
  return y[:x.shape[0]]
 runner.keep=(ws,O)
 return runner
class _Eu:
 def __init__(self,mb):
  self.op=_ls(mb,_he[mb])
 @cute.jit
 def __call__(self,w:cute.Tensor,xp:cute.Pointer,m:cutlass.Int32,y:cute.Tensor,tcnt:cute.Tensor,stream:cuda.CUstream):
  self.op(w,cute.make_tensor(xp,cute.make_layout((m,8192),stride=(8192,1))),y,tcnt,stream)
def _q0(mb):
 F=_Eu(mb)
 w,_,y,I,s=_qg(mb,F.op.tiles)
 return cute.compile(F,w,_gv(None),cutlass.Int32(0),y,I,s),F.op.tiles
def _AT(wp,mb):
 fn,F=_q0(mb)
 I=torch.zeros(2*F*4,dtype=torch.int32,device=wp.device)
 cw,ct=from_dlpack(wp,assumed_align=16),from_dlpack(I,assumed_align=16)
 def runner(x):
  m=x.shape[0]
  y=torch.empty((-(-m//mb)*mb,256),dtype=torch.float32,device=x.device)
  for i in range(0,m,mb):
   fn(cw,_gv(x[i:]),min(mb,m-i),from_dlpack(y[i:i+mb],assumed_align=16),ct,_lR(x))
  return y[:m]
 runner.keep=(wp,I)
 return runner
_uK={("qkv_gate",2304):[(8,"oob",8),(16,"oob",16),(32,"oob",32),(64,"near","64t1s3"),(192,"near","64t1s3w2"),(448,"near","64t3s1"),(1024,"near","128t7s1"),(1<<62,"near","192t11s1")],("pooler",4096):[(8,"oob",8),(16,"oob",16),(32,"oob",32),(128,"near","64t1s2"),(192,"near","64t1s2w2"),(256,"near","64t1s2"),(304,"near","128t2s2"),(320,"near","128t4s1"),(448,"near","128t2s2"),(512,"near","128t4s1"),(1<<62,"near","F1")],("unpooler",8192):[(16,"sk2",16),(32,"oob",32),(64,"near","64t1s1"),(104,"near","128t2s1"),(128,"oob",128),(768,"near","128t2s1"),(1<<62,"near","F1")],("unpooler",1024):[(7,"m",8)],("o",8192):[(7,"m",8),(16,"sk2",16),(32,"o32",32),(704,"near","128t2s1"),(768,"gen",None),(928,"near","128t4s1"),(1<<62,"gen",None)],}
def _Dm(layer,n):
 F,I=[],2
 for N,Q,O in _uK[(layer,n)]:
  F.append((I,N,Q,O))
  I=N+1
 return F if I>1<<62 else F+[(I,1<<62,"gen",None)]
_kf={1:132,2:66}
_tZ={torch.bfloat16:cutlass.BFloat16,torch.float32:cutlass.Float32,torch.int32:cutlass.Int32,torch.uint8:cutlass.Uint8}
def _ex(t,align):
 return cute.runtime.make_fake_tensor(_tZ[t.dtype],tuple(t.shape),stride=tuple(t.stride()),assumed_align=align)
def _ew(*shape,dtype=torch.bfloat16):
 return torch.empty(shape,dtype=dtype,device="meta")
def _vV(layer,m,n,k):
 s,N=cuda.CUstream(0),_kf
 if(layer,m)==("qkv_gate",128):
  w,V=_ew(n,k),_ex(_ew(n*k),16)
  return[(_k5(),(_ex(w,16),V,s)),(_lS(cutlass.Float32,(128,64),(1,1),1,True),(_ex(_ew(1,m,k).permute(1,2,0),16),_ex(w.unsqueeze(0).permute(1,2,0),16),_ex(_ew(1,m,n).permute(1,2,0),16),V,N[1],s))]
 if layer=="o"and m<=8:
  return _BW(m,n,k)
 if(layer,m)in(("o",128),("o",256)):
  w3=_ew(n,k).as_strided((n,k,1),(k,1,k))
  x3=_ew(m,k).as_strided((m,k,1),(k,1,k))
  if m==128:
   F,Q=_lq(cutlass.Float32,(64,128),(1,1),1,True),_ew(1,n,m).permute(1,2,0)
  else:
   F,Q=_lr(cutlass.Float32,(64,256),(1,1),1,True),_ew(1,m,n).permute(2,1,0)
  return[(F,(_ex(w3,16),_ex(x3,16),_ex(Q,16),N[1],s))]
 if(layer,m)==("pooler",128):
  O,I=_ew(_jk,dtype=torch.uint8),_ew(n//64*(k//64)+1,dtype=torch.int32)
  return[(_k4(m,n,k,128,4,2,2,2,1),(_ex(O,16),_ex(I,4),_ex(_ew(m,k),16),_ex(_ew(m*n),16),s))]
 if(layer,m)==("unpooler",256):
  w=_ex(_ew(n,k).t().contiguous().t().unsqueeze(0).permute(1,2,0),16)
  x=_ex(_ew(1,m,k).permute(1,2,0),16)
  F=_it(cutlass.Float32,(128,128),(2,1),1,True)
  return[(F,(x,w,_ex(_ew(1,m,n).permute(1,2,0),16),N[2],s))]
 if layer=="unpooler"and m<=8:
  return[(_o8(m,n,k,32,2),(_ex(_ew(n*k),16),_ex(_ew(m*k),16),_ex(_ew(m*n),16),make_fake_stream()))]
 raise KeyError(f"no compile list for Junyi's case {(layer, m)}")
@qkv_gate_m128_dsl_user_op
def _lp(ptr,n,*,loc=None,ip=None):
 F=','.join('$'+str(i)for i in range(n))
 N=qkv_gate_m128_llvm.inline_asm(o_m008_ir.Type.parse('!llvm.struct<('+','.join(['i32']*n)+')>'),[ptr.toint(loc=loc,ip=ip).ir_value(loc=loc,ip=ip)],f'ld.global.L1::no_allocate.v{n}.u32 {{{F}}}, [${n}];','=r,'*n+'l',has_side_effects=True,loc=loc,ip=ip)
 return tuple(_bq(qkv_gate_m128_llvm.extractvalue(_bq.mlir_type,N,[i],loc=loc,ip=ip))for i in range(n))
_ae=1
@qkv_gate_m128_dsl_user_op
def _DW(addr,v,*,loc=None,ip=None):
 _P('st.global.v4.f32 [$0], {$1,$2,$3,$4};','l,f,f,f,f,~{memory}',cutlass.Int64(addr),*v,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _D9(addr,lane,*,loc=None,ip=None):
 _P('{ .reg .pred p; bar.warp.sync -1; setp.eq.u32 p, $1, 0; @p red.release.gpu.global.add.s32 [$0], 1; }','l,r,~{memory}',cutlass.Int64(addr),_F(lane),loc=loc,ip=ip)
def _Cn(op):
 op.rld=8 if op.rp==4 else 6
 op.rbytes=16*op.rld*512
 op.r_w=op.smem
 op.r_x=op.r_w+op.rbytes
 op.r_wn=op.r_x+8*4112
 op.r_ev=op.r_wn+2048
 op.r_rs=op.r_ev+256
 op.r_pt=op.r_rs+32
 op.r_mb=op.r_pt+16*8*20*4
 op.smem=op.r_mb+16
 op.rstep=_s
def _C8(op,rw,resc,wn):
 I,_,_=cute.arch.block_idx()
 N=_F(cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16).toint())
 F=cutlass.Int32(N+op.r_mb)
 _L(F,cutlass.Int32(1))
 _L(F+8,cutlass.Int32(1))
 cute.arch.mbarrier_init_fence()
 _ac(F,cutlass.Int32(op.rbytes+2048+(256 if op.rp==3 else 0)))
 _a3(cutlass.Int32(N+op.r_w),rw.iterator.toint()+cutlass.Int64(I*op.rbytes),cutlass.Int32(op.rbytes),F)
 _a3(cutlass.Int32(N+op.r_wn),wn.iterator.toint()+cutlass.Int64((I%8)*2048),cutlass.Int32(2048),F)
 if op.rp==3:
  _a3(cutlass.Int32(N+op.r_ev),resc.iterator.toint()+cutlass.Int64(I*256),cutlass.Int32(256),F)
def _DV(op,s,rs,cta):
 I=_F(cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16).toint())
 F=cutlass.Int32(I+op.r_mb+8)
 _ac(F,cutlass.Int32(8*4096+32))
 for t in range(8):
  _a3(cutlass.Int32(I+op.r_x+t*4112),s.iterator.toint()+cutlass.Int64((t*8192+(cta%8)*1024)*4),cutlass.Int32(4096),F)
 _a3(cutlass.Int32(I+op.r_rs),rs.iterator.toint(),cutlass.Int32(32),F)
def _Co(op,warp,lane,e0x2):
 g=lane>>2
 t=lane&3
 I=_F(cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16).toint())
 _h(cutlass.Int32(I+op.r_mb),cutlass.Int32(0))
 _h(cutlass.Int32(I+op.r_mb+8),cutlass.Int32(0))
 V=I+_F(op.r_w)+_F(((warp*op.rld)*32+lane)*16)
 Z=warp*64+16*t
 xo=I+_F(op.r_x)+_F(g*4112+Z*4)
 wo=I+_F(op.r_wn)+_F(Z*2)
 r=_eb(I+_F(op.r_rs)+_F(g*4))
 ev=None
 if op.rp==3:
  ev=_dp(cutlass.Int32(I+_F(op.r_ev)+_F(lane*8)))
 F=[[_fD(0.0)]*4 for _ in range(2)]
 for j in range(4):
  if op.rp==4:
   O=[_eo(v)for v in _A(cutlass.Int32(V+2*j*512))]
   Q=[_eo(v)for v in _A(cutlass.Int32(V+(2*j+1)*512))]
  else:
   hc=_A(cutlass.Int32(V+(0,1,3,4)[j]*512))
   lb=_dp(cutlass.Int32(V+(2 if j<2 else 5)*512+(j%2)*8))
   O,Q=[],[]
   for q in range(4):
    h,l=_ka(_eo(hc[q]),_eo(lb[q//2]),e0x2,0x1100 if q%2==0 else 0x3322)
    O.append(h)
    Q.append(l)
   O,Q=_mx(O,Q,_eo(ev[0]),_eo(ev[1]),_eo(warp),j)
  Y=_A(cutlass.Int32(xo+16*j))
  wq=_dp(cutlass.Int32(wo+8*j))
  S0=_ui(Y[0],Y[1],r,wq[0])
  S1=_ui(Y[2],Y[3],r,wq[1])
  for k in range(3):
   a=min(k,1)
   F[a]=_cC(F[a],O,S0[k],S1[k])
   F[a]=_cC(F[a],Q,S0[k],S1[k])
  if _ae:
   _f4(e0x2)
 N=[F[0][i]+F[1][i]for i in range(4)]
 o=I+_F(op.r_pt)+_F(((warp*8+2*t)*20+g)*4)
 _b0(o,N[0])
 _b0(o+80,N[1])
 _b0(o+32,N[2])
 _b0(o+112,N[3])
def _C7(op,part,rc,cta,lane):
 O=_F(cute.arch.get_dyn_smem(cutlass.Uint8,alignment=16).toint())
 I=lane>>3
 F=lane&7
 v=_bv([_gQ(O+_F(op.r_pt)+_F(((N*8+F)*20+4*I)*4))for N in range(16)])
 _DW(part.iterator.toint()+cutlass.Int64((((cta%8)*8+F)*256+(cta//8)*16+4*I)*4),v)
 _D9(rc.iterator.toint()+cutlass.Int64(_nz*4),lane)
class _C6(_hA):
 @cute.jit
 def __call__(self,wb:cute.Tensor,x:cute.Tensor,y:cute.Tensor,esc:cute.Tensor,base4:cutlass.Uint32,rw:cute.Tensor,resc:cute.Tensor,s:cute.Tensor,rs:cute.Tensor,wn:cute.Tensor,part:cute.Tensor,rc:cute.Tensor,e0x2:cutlass.Uint32,stream:cuda.CUstream):
  self.kernel(wb,x,y,esc,base4,rw,resc,s,rs,wn,part,rc,e0x2).launch(use_pdl=True,grid=(self.ctas,1,1),block=(self.nt,1,1),max_number_threads=(self.nt,1,1),smem=self.smem,stream=stream,min_blocks_per_mp=self.minb)
def _qx(fmt):
 F=_C6(_h9,fmt)
 I,N=cutlass.Float32,cutlass.BFloat16
 return cute.compile(F,_R(cutlass.Uint8,(F.n*F.k*3//2,)),_R(N,(8,F.k)),_R(N,(8,F.n)),_R(cutlass.Int32,(F.g*_l,)),cutlass.Uint32(0),_R(cutlass.Uint8,(128*F.rbytes,)),_R(cutlass.Int32,(128*_l*2,)),_R(I,(8,8192)),_R(I,(8,)),_R(N,(8192,)),_R(I,(8,8,256)),_R(cutlass.Int32,(_nz+4,)),cutlass.Uint32(0),cuda.CUstream(0),options=_iV)
def _g8_rp_compile_all():
 for F in(3,4):
  _qx(F)
 return _v1_b1__compile_all(_ae)
def _Bk(pooler,router):
 F,Q,b4=pooler.held
 I,O=router.held[:2]
 fn=_qx(router.op.fmt)
 N=F.device
 part=torch.empty((8,8,256),dtype=torch.float32,device=N)
 V=torch.cat([_og(_dr,_gt,_bB,_s,N),torch.zeros(_nz+4-(_gt+2*_bB+2),dtype=torch.int32,device=N)])
 cs,ce,crw,cre,cp,ct=(from_dlpack(v,assumed_align=16)for v in(F,Q,I,O,part,V))
 b4,e0=cutlass.Uint32(b4),cutlass.Uint32(router.e0)
 def runner(x,s,rstd,w):
  y=torch.empty((8,_i4),dtype=torch.bfloat16,device=x.device)
  fn(cs,from_dlpack(x,assumed_align=16),from_dlpack(y,assumed_align=16),ce,b4,crw,cre,from_dlpack(s,assumed_align=16),from_dlpack(rstd,assumed_align=16),from_dlpack(w,assumed_align=16),cp,ct,e0,cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
  return y,part
 runner.ticket=V
 runner.held=(F,Q,I,O,V,part)
 return runner
_lB=512*16*256
_jM=_lB+3*8192
_oL=_jM+2*8192
_lC=_oL+512*4
_oK=_lC+2*256*512
_lD=_oK+256
_qw=_lD+8192
@qkv_gate_m128_dsl_user_op
def _gd(addr,*,loc=None,ip=None):
 return cutlass.Float32(qkv_gate_m128_llvm.inline_asm(cutlass.Float32.mlir_type,[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.cg.f32 $0, [$1];','=f,l',has_side_effects=True,loc=loc,ip=ip))
@qkv_gate_m128_dsl_user_op
def _C3(addr,*,loc=None,ip=None):
 F=qkv_gate_m128_llvm.inline_asm(_p(4,'f32'),[cutlass.Int64(addr).ir_value(loc=loc,ip=ip)],'ld.global.cg.v4.f32 {$0,$1,$2,$3}, [$4];','=f,=f,=f,=f,l',has_side_effects=True,loc=loc,ip=ip)
 return _q(F,4,cutlass.Float32,loc,ip)
@qkv_gate_m128_dsl_user_op
def _ij(addr,v,*,loc=None,ip=None):
 _P('st.global.f32 [$0], $1;','l,f,~{memory}',cutlass.Int64(addr),cutlass.Float32(v),loc=loc,ip=ip)
_zH={("pooler",32)}
_aq=3
_h8.pv1_cv=None
class _xN(_h8):
 pv1_cv=100
import os
from typing import TypedDict
from cutlass import BFloat16,Float32,Int32,Int64,const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode,warpgroup
from cutlass.cutlass_dsl import T,dsl_user_op
from cutlass.utils import LayoutEnum
class _C_(TypedDict):
 bs:int
 d_hidden:int
 d_expert:int
 n_experts:int
 local_start:int
 local_count:int
 top_k:int
 sharding:str
class _e9(TypedDict):
 hidden_states:torch.Tensor
 topk_ids:torch.Tensor
 topk_weights:torch.Tensor
 config:_C_
def _r(ret,args,code,cons,side_effects=False):
 return llvm.inline_asm(ret,args,code,cons,has_side_effects=side_effects,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT)
def _i(v,ty):
 return ty(v).ir_value()
def _au(st,ty,n):
 return tuple(ty(llvm.extractvalue(ty.mlir_type,st,[i]))for i in range(n))
def _g(t:cute.Tensor)->Int64:
 return t.iterator.toint()
@dsl_user_op
def _ge(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(addr,Int64)],"ld.global.b32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _d7(addr:Int64,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(addr,Int64)],"ld.global.f32 $0, [$1];","=f,l",side_effects=True))
@dsl_user_op
def _gX(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*4),[_i(addr,Int64)],"ld.global.v4.f32 {$0, $1, $2, $3}, [$4];","=f,=f,=f,=f,l",side_effects=True)
 return _au(F,Float32,4)
@dsl_user_op
def _aB(addr:Int64,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(addr,Int64)],"ld.global.cg.f32 $0, [$1];","=f,l",side_effects=True))
@dsl_user_op
def _oe(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(addr,Int64)],"ld.acquire.gpu.global.s32 $0, [$1];","=r,l",side_effects=True))
@cute.jit
def _a_(addr:Int64,v:Int32):
 cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};",read_only_args=[addr,v])
@dsl_user_op
def _bF(addr:Int64,v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(addr,Int64),_i(v,Int32)],"atom.global.add.u32 $0, [$1], $2;","=r,l,r",side_effects=True))
@dsl_user_op
def _hf(addr:Int32,v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(addr,Int32),_i(v,Int32)],"atom.shared.add.u32 $0, [$1], $2;","=r,r,r",side_effects=True))
@cute.jit
def _aU(addr:Int64,v:Int32):
 cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _bw(addr:Int64,v:Float32):
 cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _al(addr:Int64,a:Int32,b:Int32):
 cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};",read_only_args=[addr,a,b])
@cute.jit
def _v2(addr:Int64,v:Float32):
 cute.arch.inline_ptx("{{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, {$r1};\n\tst.global.b16 [{$r0}], h;\n\t}}",read_only_args=[addr,v])
@dsl_user_op
def _n(addr:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(addr,Int32)],"ld.shared.u32 $0, [$1];","=r,r",side_effects=True))
@dsl_user_op
def _aa(addr:Int32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(addr,Int32)],"ld.shared.f32 $0, [$1];","=f,r",side_effects=True))
@dsl_user_op
def _c4(addr:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*4),[_i(addr,Int32)],"ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _au(F,Int32,4)
@dsl_user_op
def _ey(addr:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*2),[_i(addr,Int32)],"ld.shared.v2.u32 {$0, $1}, [$2];","=r,=r,r",side_effects=True)
 return _au(F,Int32,2)
@cute.jit
def _x(addr:Int32,v:Int32):
 cute.arch.inline_ptx("st.shared.u32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _ax(addr:Int32,v:Float32):
 cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _aZ(dst:Int32,src:Int64,size:Int32):
 cute.arch.inline_ptx("cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",read_only_args=[dst,src,size])
def _by(n:int):
 cute.arch.inline_ptx(f"cp.async.wait_group {n};")
@cute.jit
def _M(barrier_id:Int32,count:Int32):
 cute.arch.inline_ptx("bar.sync {$r0}, {$r1};",read_only_args=[barrier_id,count])
def _hI():
 cute.arch.inline_ptx("bar.warp.sync -1;")
def _ug():
 cute.arch.inline_ptx("membar.gl;")
@cute.jit
def _bK(ns:Int32):
 cute.arch.inline_ptx("nanosleep.u32 {$r0};",read_only_args=[ns])
@dsl_user_op
def _m8(addr:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*4),[_i(addr,Int32)],"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _au(F,Int32,4)
@dsl_user_op
def _rg(a,b0:Int32,b1:Int32,c,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*4),[_i(v,Int32)for v in a]+[_i(b0,Int32),_i(b1,Int32)]+[_i(v,Float32)for v in c],"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, ""{$10, $11, $12, $13};","=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
 return _au(F,Float32,4)
@dsl_user_op
def _bf(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(x,Float32)],"rsqrt.approx.f32 $0, $1;","=f,f"))
@dsl_user_op
def _v(lo:Float32,hi:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(lo,Float32),_i(hi,Float32)],"cvt.rn.bf16x2.f32 $0, $2, $1;","=r,f,f"))
@dsl_user_op
def _d8(v:Int32,d:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(v,Int32),_i(d,Int32)],"shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;","=r,r,r",side_effects=True))
@dsl_user_op
def _b8(v:Int32,m:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(v,Int32),_i(m,Int32)],"shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;","=r,r,r",side_effects=True))
@dsl_user_op
def _f(v:Float32,m:Int32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(v,Float32),_i(m,Int32)],"shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;","=f,f,r",side_effects=True))
@dsl_user_op
def _K(v:Int32,src:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(v,Int32),_i(src,Int32)],"shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;","=r,r,r",side_effects=True))
@dsl_user_op
def _bZ(v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(v,Int32)],"popc.b32 $0, $1;","=r,r"))
@cute.jit
def _L(addr:Int32,count:Int32):
 cute.arch.inline_ptx("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};",read_only_args=[addr,count])
@cute.jit
def _J(addr:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];",read_only_args=[addr])
@cute.jit
def _Y(addr:Int32):
 cute.arch.inline_ptx("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];",read_only_args=[addr])
@cute.jit
def _qE(addr:Int32,n:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}], {$r1};",read_only_args=[addr,n])
@cute.jit
def _h(addr:Int32,parity:Int32):
 cute.arch.inline_ptx("{{\n\t.reg .pred q;\n\tWAIT1:\n\tmbarrier.try_wait.parity.shared::cta.b64 q, [{$r0}], {$r1};\n\t""@!q bra WAIT1;\n\t}}",read_only_args=[addr,parity])
@cute.jit
def _pv(addr:Int32,nbytes:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};",read_only_args=[addr,nbytes])
from cutlass import Uint8,Uint32
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T as _MT
import dataclasses as _mx_dc
_Es,_Et,_nc=128,128,64
@dsl_user_op
def _A(addr:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.i32()]*4),[_i(addr,Int32)],"ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _au(F,Int32,4)
@dsl_user_op
def _dp(addr:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.i32()]*2),[_i(addr,Int32)],"ld.shared.v2.u32 {$0, $1}, [$2];","=r,=r,r",side_effects=True)
 return _au(F,Int32,2)
@cute.jit
def _ac(mbar_smem:Int32,nbytes:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};",read_only_args=[mbar_smem,nbytes])
@cute.jit
def _e_(mbar_smem:Int32,nbytes:Int32):
 cute.arch.inline_ptx("mbarrier.complete_tx.shared::cta.b64 [{$r0}], {$r1};",read_only_args=[mbar_smem,nbytes])
@cute.jit
def _a3(dst_smem:Int32,src_gmem:Int64,nbytes:Int32,mbar_smem:Int32):
 cute.arch.inline_ptx("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",read_only_args=[dst_smem,src_gmem,nbytes,mbar_smem])
@dsl_user_op
def _bP(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(addr,Int64)],"ld.global.cg.b32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _i1(addr:Int64,*,loc=None,ip=None)->Float32:
 return Float32(_r(_MT.f32(),[_i(addr,Int64)],"ld.global.cg.f32 $0, [$1];","=f,l",side_effects=True))
@dsl_user_op
def _ez(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(addr,Int64)],"ld.acquire.gpu.global.s32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _aR(mask:Int32,v:Int32,src:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(mask,Int32),_i(v,Int32),_i(src,Int32)],"shfl.sync.idx.b32 $0, $2, $3, 0x1f, $1;","=r,r,r,r",side_effects=True))
@dsl_user_op
def _eS(v:Int32,d:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(v,Int32),_i(d,Int32)],"shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;","=r,r,r",side_effects=True))
@dsl_user_op
def _fa(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(_MT.f32(),[_i(x,Float32)],"rsqrt.approx.ftz.f32 $0, $1;","=f,f"))
@dsl_user_op
def _ah(a:Float32,b:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(a,Float32),_i(b,Float32)],"cvt.rn.bf16x2.f32 $0, $2, $1;","=r,f,f"))
@dsl_user_op
def _dT(a:Int32,b:Int32,sel:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(a,Int32),_i(b,Int32),_i(sel,Int32)],"prmt.b32 $0, $1, $2, $3;","=r,r,r,r"))
@dsl_user_op
def _jO(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.i32()]*4),[_i(addr,Int64)],"ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,l",side_effects=True)
 return _au(F,Int32,4)
@dsl_user_op
def _bA(w:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.f32()]*2),[_i(w,Int32)],"{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.f32.bf16 $0, l;\n\tcvt.f32.bf16 $1, h;\n\t}","=f,=f,r")
 return _au(F,Float32,2)
@cute.jit
def _fb(addr:Int64,a:Int32,b:Int32,c:Int32,d:Int32):
 cute.arch.inline_ptx("st.global.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@dsl_user_op
def _cW(addr:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.i32()]*4),[_i(addr,Int32)],"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _au(F,Int32,4)
@dsl_user_op
def _c8(a,b0:Int32,b1:Int32,c,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.f32()]*4),[_i(v,Int32)for v in a]+[_i(b0,Int32),_i(b1,Int32)]+[_i(v,Float32)for v in c],"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, ""{$10, $11, $12, $13};","=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
 return _au(F,Float32,4)
@dsl_user_op
def _oh(*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[],"mov.u32 $0, %laneid;","=r",side_effects=True))
@dsl_user_op
def _bu(v:Int32,*,loc=None,ip=None)->Float32:
 return Float32(_r(_MT.f32(),[_i(v,Int32)],"mov.b32 $0, $1;","=f,r"))
@dsl_user_op
def _B(addr:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(addr,Int32)],"ld.shared.u32 $0, [$1];","=r,r",side_effects=True))
@cute.jit
def _dU(addr:Int32,a:Int32,b:Int32,c:Int32,d:Int32):
 cute.arch.inline_ptx("st.shared.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@cute.jit
def _eH(addr:Int32,a:Int32,b:Int32,c:Int32,d:Int32):
 cute.arch.inline_ptx("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@cute.jit
def _kY(addr:Int32,a:Int32,b:Int32):
 cute.arch.inline_ptx("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [{$r0}], {{$r1}, {$r2}};",read_only_args=[addr,a,b])
@cute.jit
def _gq():
 cute.arch.inline_ptx("cp.async.bulk.wait_group 0;",read_only_args=[])
@cute.jit
def _fO():
 cute.arch.inline_ptx("cp.async.bulk.wait_group.read 0;",read_only_args=[])
@cute.jit
def _eR():
 cute.arch.inline_ptx("fence.proxy.async.shared::cta;",read_only_args=[])
@cute.jit
def _fP(addr:Int32,v:Int32):
 cute.arch.inline_ptx("red.shared.add.u32 [{$r0}], {$r1};",read_only_args=[addr,v])
_rh=torch.arange(32)
_iO,_iP=_rh//4,_rh%4
_si=torch.stack([_iO,_iO,_iO+8,_iO+8,_iO,_iO,_iO+8,_iO+8],1)
_uh=torch.stack([2*_iP,2*_iP+1,2*_iP,2*_iP+1,2*_iP+8,2*_iP+9,2*_iP+8,2*_iP+9],1)
_iN=(((15,8,7,6),(31,24,23,22)),((5,30,29,28),(21,14,13,12)),((2,27,26,25),(18,11,10,9)),((3,1,0,4),(19,17,16,20)))
_nc=64
_li=0x7680
def _nd(sf:torch.Tensor):
 s=sf.float()
 V=s<0
 s=s.abs()
 O=(s*2.0**119).to(torch.bfloat16).view(torch.int16).to(torch.int32)
 I=s==0
 F=torch.where(I,torch.zeros_like(O),O-_li)
 if bool(((F&0xF)!=0).any())or bool((F<0).any())or bool((F>>4>255).any()):
  raise ValueError("a block scale is outside what the scale code can hold")
 F=(F>>4).to(torch.uint8)
 N=(F.to(torch.int32)*16+_li).to(torch.int16).view(torch.bfloat16).float()/2.0**119
 if not torch.equal(torch.where(I,s,N),s):
  raise ValueError("scale encoding is not lossless")
 return F,I,V
def _td(w:torch.Tensor,sf:torch.Tensor,gated:bool,chunk:int=8):
 ap,n,kh=w.shape
 k=kh*2
 O=w.device
 Z,an=_si.to(O),_uh.to(O)
 N=None
 if gated:
  Q=n//2
  aj=torch.arange(Q//8,device=O)[:,None]*8+torch.arange(8,device=O)
  N=torch.stack((aj,aj+Q),1).reshape(-1)
 V,Y=[],[]
 for e0 in range(0,ap,chunk):
  wc,sc=w[e0:e0+chunk],sf[e0:e0+chunk]
  if N is not None:
   wc,sc=wc[:,N],sc[:,N]
  ch=wc.shape[0]
  au,az,aD=_nd(sc)
  F=torch.stack((wc&0xF,wc>>4),-1).reshape(ch,n,k//16,16)
  F=torch.where(az[...,None],torch.zeros_like(F),F)
  F=torch.where(aD[...,None],F^8,F)
  F=F.reshape(ch,n//16,16,k//_nc,4,16)
  I=F[:,:,Z,:,:,an]
  I=I.permute(2,4,3,0,5,1).to(torch.int32)
  al=torch.zeros(I.shape[:-1],dtype=torch.int32,device=O)
  for aF,ag in enumerate(_iN):
   for aw,aq in enumerate(ag):
    c=I[...,2*aF+aw]
    for aB,aE in zip((3,2,1,0),aq):
     al|=((c>>aB)&1)<<aE
  ah=al.contiguous().view(torch.uint8)
  V.append(ah.reshape(ch,k//_nc,n//16,512).contiguous())
  ay=au.reshape(ch,n//16,2,8,k//_nc,4).permute(0,4,1,3,5,2)
  Y.append(ay.reshape(ch,k//_nc,n//16,64).contiguous())
 return torch.cat(V),torch.cat(Y)
_yd=torch.arange(32)
_G,_T=_yd//4,_yd%4
_rY=torch.stack([_G,_G,_G+8,_G+8,_G,_G,_G+8,_G+8],1)
_vw=torch.stack([2*_T,2*_T+1,2*_T,2*_T+1,2*_T+8,2*_T+9,2*_T+8,2*_T+9],1)
BK=64
def _zO(w:torch.Tensor,sf:torch.Tensor,gated:bool,chunk:int=8):
 ap,n,kh=w.shape
 k=kh*2
 O=w.device
 Z,an=_rY.to(O),_vw.to(O)
 N=None
 if gated:
  Q=n//2
  aj=torch.arange(Q//8,device=O)[:,None]*8+torch.arange(8,device=O)
  N=torch.stack((aj,aj+Q),1).reshape(-1)
 V,Y=[],[]
 for e0 in range(0,ap,chunk):
  wc,sc=w[e0:e0+chunk],sf[e0:e0+chunk]
  if N is not None:
   wc,sc=wc[:,N],sc[:,N]
  ch=wc.shape[0]
  au,az,aD=_nd(sc)
  F=torch.stack((wc&0xF,wc>>4),-1).reshape(ch,n,k//16,16)
  F=torch.where(az[...,None],torch.zeros_like(F),F)
  F=torch.where(aD[...,None],F^8,F)
  F=F.reshape(ch,n//16,16,k//BK,4,16)
  I=F[:,:,Z,:,:,an]
  I=I.permute(2,4,3,0,5,1).to(torch.int32)
  al=torch.zeros(I.shape[:-1],dtype=torch.int32,device=O)
  for aF,ag in enumerate(_iN):
   for aw,aq in enumerate(ag):
    c=I[...,2*aF+aw]
    for aB,aE in zip((3,2,1,0),aq):
     al|=((c>>aB)&1)<<aE
  ah=al.contiguous().view(torch.uint8)
  V.append(ah.reshape(ch,k//BK,n//16,512).contiguous())
  ay=au.reshape(ch,n//16,2,8,k//BK,4).permute(0,4,1,3,5,2)
  Y.append(ay.reshape(ch,k//BK,n//16,64).contiguous())
 return torch.cat(V),torch.cat(Y)
def _B4(dev)->tuple:
 return(torch.empty(_l*256*64*2*576,dtype=torch.uint8,device=dev),torch.empty(_l*4*256*16*576,dtype=torch.uint8,device=dev))
def _B3(mx:dict,buf:tuple)->dict:
 e=_l
 I=mx["w13q"].view(e,64,256,2,512).permute(0,2,1,3,4)
 N=mx["w13s"].view(e,64,256,2,64).permute(0,2,1,3,4)
 O=mx["w2q"].view(e,64,4,16,4,32,4,4).permute(0,2,1,6,3,5,4,7).reshape(e,4,256,16,512)
 Q=mx["w2s"].view(e,64,4,16,4,8,4,2).permute(0,2,1,6,3,5,4,7).reshape(e,4,256,16,64)
 torch.cat((I,N),-1,out=buf[0].view(e,256,64,2,576))
 torch.cat((O,Q),-1,out=buf[1].view(e,4,256,16,576))
 return{"w13":buf[0],"w2":buf[1]}
@dsl_user_op
def _aL(p:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(p,Int32)],"{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tvote.sync.ballot.b32 $0, q, 0xffffffff;\n\t}","=r,r",side_effects=True))
_o=4096
_a=8
_ai=1e-8
def _da(sel:str)->str:
 return("{\n\t.reg .b32 s, sg, sg8, v0, v1, v2, v3, t0, t1;\n\t.reg .b16 sl, sh;\n\t"f"prmt.b32 s, $5, 0, {sel};\n\t""mad.lo.u32 s, s, $6, 0x76807680;\n\t""mov.b32 {sl, sh}, s;\n\t""mov.b32 sg, {sl, sl};\n\t""mov.b32 sg8, {sh, sh};\n\t""and.b32 v0, $4, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 10;\n\tand.b32 v1, t0, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 13;\n\tand.b32 v2, t0, 0x81C081C0;\n\t""and.b32 t1, $4, 0x001B001B;\n\tmul.lo.u32 t1, t1, 4228;\n\tand.b32 v3, t1, 0x81C081C0;\n\t""mul.rn.bf16x2 $0, v0, sg;\n\tmul.rn.bf16x2 $1, v1, sg8;\n\t""mul.rn.bf16x2 $2, v2, sg;\n\tmul.rn.bf16x2 $3, v3, sg8;\n\t}")
@dsl_user_op
def _i8(q:Int32,s:Int32,mul:Int32,m26:Int32,high:cutlass.Constexpr,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.i32()]*4),[_i(q,Int32),_i(s,Int32),_i(mul,Int32),_i(m26,Int32)],_da("0x4342"if high else"0x4140").replace("mul.lo.u32 t1, t1, 4228;","mul.lo.u32 t1, t1, $7;"),"=r,=r,=r,=r,r,r,r,r")
 return _au(F,Int32,4)
@dsl_user_op
def _dg(*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[],"{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\tshr.u32 n, n, 16;\n\t""add.u32 $0, n, 16;\n\t}","=r",side_effects=True))
@dsl_user_op
def _aG(gt:Float32,up:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(_MT.f32(),[_i(gt,Float32),_i(up,Float32)],"{\n\t.reg .f32 e, d;\n\t""mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t""add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t""mul.ftz.f32 $0, $0, $2;\n\t}","=f,f,f"))
_ad=132
_k=16
_qp=(_k+2)*32
_cG=_k*32
_aP=7
_bb=576
_av=32*_bb
_lx=4*_av
_hE=16*_bb
_w=256
_fB=2*4096+16
_gU=_k*2*32*16
_fn=68*4
_gV=16*_aP+72
_kS=_gV+8
_fA=300
_bR=5
_a0=384
_aM=512
_jI=640
_gm=1536
_ej=34816
_ei=_gm+_e*_fB
_el=_ei+128
_ek=_el+128
_l1=768
_hS=(2*_e+_l+1)//2*2
assert _ek+128<=_ej and _l1>=_jI+128
_cT=_ej+_aP*_av
_ig=_cT+2*_gU
_mP=_ig+_a*256
_n8=_mP+_k*4*_fn
_fC=_a*_e
_iL=_iN==_iN
_pi=bool(_ae)or _iL
_l2=bool(_ae)and not _iL
_n9=("shl.b32 t0, $4, 6;\n\tand.b32 v1, t0, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 12;\n\tand.b32 v2, t0, 0x81C081C0;\n\t""shl.b32 t0, $4, 2;\n\tand.b32 t0, t0, 0x80C080C0;\n\t""shr.b32 t1, $4, 6;\n\tand.b32 t1, t1, 0x01000100;\n\tor.b32 v3, t0, t1;\n\t")
_pj=("shf.l.wrap.b32 t0, $4, $4, 10;\n\tand.b32 v1, t0, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 13;\n\tand.b32 v2, t0, 0x81C081C0;\n\t""and.b32 t1, $4, 0x001B001B;\n\tmul.lo.u32 t1, t1, $7;\n\tand.b32 v3, t1, 0x81C081C0;\n\t")
@dsl_user_op
def _xv(v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(v,Int32)],"redux.sync.or.b32 $0, $1, 0xffffffff;","=r,r",side_effects=True))
@dsl_user_op
def _gW(mask:Int32,n:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(mask,Int32),_i(n,Int32)],"fns.b32 $0, $1, 0, $2;","=r,r,r"))
@dsl_user_op
def _s5(*,loc=None,ip=None)->Int64:
 return Int64(_r(_MT.i64(),[],"mov.u64 $0, %globaltimer;","=l",side_effects=True))
@dsl_user_op
def _kp(q:Int32,s:Int32,mul:Int32,m26:Int32,high:cutlass.Constexpr,*,loc=None,ip=None):
 if not _l2:
  return _i8(q,s,mul,m26,high)
 F=_da("0x4342"if high else"0x4140")
 assert F.count(_n9)==1
 I=_r(llvm.StructType.get_literal([_MT.i32()]*4),[_i(q,Int32),_i(s,Int32),_i(mul,Int32),_i(m26,Int32)],F.replace(_n9,_pj),"=r,=r,=r,=r,r,r,r,r")
 return _au(I,Int32,4)
@dsl_user_op
def _r5(*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[],"mov.u32 $0, %smid;","=r",side_effects=True))
@dsl_user_op
def _Z(v:Float32,src:Int32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(v,Float32),_i(src,Int32)],"shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;","=f,f,r",side_effects=True))
@dsl_user_op
def _jJ(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.f32()]*4),[_i(addr,Int64)],"ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];","=f,=f,=f,=f,l",side_effects=True)
 return _au(F,Float32,4)
@cute.jit
def _le(addr:Int64,v0:Int32,v1:Int32,v2:Int32,v3:Int32):
 cute.arch.inline_ptx("red.global.add.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,v0,v1,v2,v3])
@cute.jit
def _ym(addr:Int64,v:Float32):
 cute.arch.inline_ptx("red.global.add.f32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _kq(addr:Int32,a:Float32,b:Float32,c:Float32,d:Float32):
 cute.arch.inline_ptx("st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@cute.jit
def _d5(addr:Int32,v:Float32):
 cute.arch.inline_ptx("{{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, {$r1};\n\tst.shared.b16 [{$r0}], h;\n\t}}",read_only_args=[addr,v])
@cute.jit
def _c6(mDbg:cute.Tensor,ev:cutlass.Constexpr):
 if const_expr(_s):
  F,_,_=cute.arch.block_idx()
  cute.arch.inline_ptx("st.global.u64 [{$r0}], {$r1};",read_only_args=[_g(mDbg)+(Int64(F)*_k+ev)*8,_s5()])
@cute.jit
def _vK(mDbg:cute.Tensor):
 if const_expr(_s):
  F,_,_=cute.arch.block_idx()
  I=Int64(_r5())
  cute.arch.inline_ptx("st.global.u64 [{$r0}], {$r1};",read_only_args=[_g(mDbg)+(Int64(F)*_k+13)*8,I])
@cute.jit
def _ck(key:Int32,mask:cutlass.Constexpr):
 if const_expr(_s):
  _bK(((key*Int32(-1640531535))>>7)&mask)
@cute.jit
def _Ba(idv:Int32,n_tok:Int32,cta:Int32,lane:Int32,info:cute.Tensor):
 V=(idv>=0)&(idv<_l)
 O=_xv(cutlass.select_(V,Int32(1)<<(idv&31),Int32(0)))
 Z=_bZ(O)
 F=_ad//cutlass.max(Z,Int32(1))
 N=cta//F
 e=Int32(-1)
 if N<Z:
  e=_gW(O,N+1)
 Y=cta-N*F
 info[0]=e
 info[1]=_aL(cutlass.select_(V&(idv==e),Int32(1),Int32(0)))
 I=_w//F
 Q=_w-I*F
 info[2]=Y*I+cutlass.min(Y,Q)
 info[3]=info[2]+I+cutlass.select_(Y<Q,Int32(1),Int32(0))
 info[4]=F
 info[5]=_aL(cutlass.select_(V,Int32(1),Int32(0)))
 info[6]=Y
 info[7]=idv
@dsl_user_op
def _qq(*,loc=None,ip=None)->Int64:
 F="evict_first"if _ae else"evict_normal"
 return Int64(_r(_MT.i64(),[],f"createpolicy.fractional.L2::{F}.b64 $0, 1.0;","=l",side_effects=True))
@cute.jit
def _ih(dst:Int32,src:Int64,nbytes:Int32,mbar:Int32,pol:Int64):
 if const_expr(_ae):
  cute.arch.inline_ptx("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [{$r0}], [{$r1}], {$r2}, ""[{$r3}], {$r4};",read_only_args=[dst,src,nbytes,mbar,pol])
 else:
  _a3(dst,src,nbytes,mbar)
@cute.jit
def _t7(sb:Int32,x:Int64,n_tok:Int32):
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 F=sb+_s+16*_aP
 _ac(F,n_tok*8192)
 for t in cutlass.range(n_tok,unroll=1):
  _a3(sb+_gm+t*_fB,x+Int64(t)*8192,Int32(8192),F)
@cute.jit
def _zu(mDbg:cute.Tensor,ev:cutlass.Constexpr,v:Int32):
 if const_expr(_s):
  F,_,_=cute.arch.block_idx()
  cute.arch.inline_ptx("st.global.u64 [{$r0}], {$r1};",read_only_args=[_g(mDbg)+(Int64(F)*_k+ev)*8,Int64(v)])
@dsl_user_op
def _Au(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(addr,Int64)],"atom.global.inc.u32 $0, [$1], 2147483647;","=r,l",side_effects=True))
@cute.jit
def _xu(sb:Int32,w13:Int64,w2:Int64,e:Int32,g0:Int32,g1:Int32,rot:Int32,xn:Int32,xpool:Int32,xcnt:Int32,ctr:Int64,mDbg:cute.Tensor,x:Int64,n_tok:Int32,uw:Int64,ut:Int64,upmax:Int32,ucta:Int32):
 N=sb+_s
 Q=N+8*_aP
 Z=sb+_ej
 I=Int32(0)
 F=Int32(0)
 O=Int32(0)
 ae=Int64(0)
 if const_expr(_ae):
  ae=_qq()
 ak=Int32(0)
 xg=Int32(-1)
 for p0 in cutlass.range(g0,g1,_a,unroll=1):
  Y=cutlass.min(g1-p0,Int32(_a))
  pe=Y
  ca=Y*4
  ua=Y*4
  if xn!=0:
   ca=cutlass.max(4*Y-6,Int32(0))
   ua=4*Y-4
  for i in cutlass.range(ca,unroll=1):
   V=p0+(i>>2)
   if(xn!=0)&((i>>2)==Y-1):
    V=xg
   _ck(I+g0,255)
   if const_expr(_fA>0):
    if I==1:
     _bK(Int32(_fA))
   if(I>=_bR)&(I<_aP):
    _h(N+8*(I-_bR),Int32(0))
   _h(Q+8*F,O^1)
   _ac(N+8*F,Int32(_av))
   if const_expr(_s==2):
    _e_(N+8*F,Int32(_av))
   else:
    _ih(Z+F*_av,w13+(Int64(e)*_w+Int64(V))*_lx+Int64(i&3)*_av,Int32(_av),N+8*F,ae)
   I=I+1
   F=F+1
   if F==_aP:
    F=Int32(0)
    O=O^1
  if xn!=0:
   ak=_Au(ctr)
  for i in cutlass.range(ca,ua,unroll=1):
   V=p0+(i>>2)
   if(xn!=0)&((i>>2)==Y-1):
    V=xg
   _ck(I+g0,255)
   if const_expr(_fA>0):
    if I==1:
     _bK(Int32(_fA))
   if(I>=_bR)&(I<_aP):
    _h(N+8*(I-_bR),Int32(0))
   _h(Q+8*F,O^1)
   _ac(N+8*F,Int32(_av))
   if const_expr(_s==2):
    _e_(N+8*F,Int32(_av))
   else:
    _ih(Z+F*_av,w13+(Int64(e)*_w+Int64(V))*_lx+Int64(i&3)*_av,Int32(_av),N+8*F,ae)
   I=I+1
   F=F+1
   if F==_aP:
    F=Int32(0)
    O=O^1
  if xn!=0:
   xg=cutlass.select_(ak<xcnt,xpool+ak,Int32(-1))
   _ck(g0*7+3,1023)
   _x(sb+_kS,xg)
   _J(sb+_gV)
   if xg<0:
    pe=Y-1
  for i in cutlass.range(ua,4*pe,unroll=1):
   V=p0+(i>>2)
   if(xn!=0)&((i>>2)==Y-1):
    V=xg
   _ck(I+g0,255)
   if const_expr(_fA>0):
    if I==1:
     _bK(Int32(_fA))
   if(I>=_bR)&(I<_aP):
    _h(N+8*(I-_bR),Int32(0))
   _h(Q+8*F,O^1)
   _ac(N+8*F,Int32(_av))
   if const_expr(_s==2):
    _e_(N+8*F,Int32(_av))
   else:
    _ih(Z+F*_av,w13+(Int64(e)*_w+Int64(V))*_lx+Int64(i&3)*_av,Int32(_av),N+8*F,ae)
   I=I+1
   F=F+1
   if F==_aP:
    F=Int32(0)
    O=O^1
  _zu(mDbg,15,pe)
  for qi in cutlass.range(_e,unroll=1):
   au=w2+(Int64(e)*_e+Int64((qi+rot)%_e))*_w*_hE
   for gg in cutlass.range(0,pe,2,unroll=1):
    aj=cutlass.min(pe-gg,Int32(2))
    _h(Q+8*F,O^1)
    _ac(N+8*F,aj*_hE)
    if const_expr(_s==2):
     _e_(N+8*F,aj*_hE)
    else:
     for gi in cutlass.range_constexpr(2):
      if gi<aj:
       V=p0+gg+gi
       if(xn!=0)&(gg+gi==Y-1):
        V=xg
       _ih(Z+F*_av+gi*_hE,au+Int64(V)*_hE,Int32(_hE),N+8*F,ae)
    I=I+1
    F=F+1
    if F==_aP:
     F=Int32(0)
     O=O^1
 if const_expr(_ae):
  _ub(sb,F,O,uw,ut,upmax,ucta)
@cute.jit
def _yn(sb:Int32,lane:Int32,g0:Int32,g1:Int32,gs:Float32,xn:Int32):
 I=sb+_s+8*(2*_aP+1)
 rb=lane//16
 g=(lane%16)//2
 t=lane%2
 f=8*rb+g
 ag=sb+_cT+(rb*32+4*g+t)*16
 Y=sb+_ig+(2*t)*32+f*2
 F=Int32(0)
 for p0 in cutlass.range(g0,g1,_a,unroll=1):
  V=cutlass.min(g1-p0,Int32(_a))
  Z=V
  for N in cutlass.range(V,unroll=1):
   if(xn!=0)&(N==V-2):
    _h(sb+_gV,Int32(0))
    if _n(sb+_kS)<0:
     Z=V-1
   if N<Z:
    Q=F&1
    _h(I+8*Q,(F>>1)&1)
    O=[Float32(0.0)]*4
    for w in cutlass.range_constexpr(_k):
     q=_A(ag+Q*_gU+w*1024)
     O=[O[i]+_bu(q[i])for i in range(4)]
    cute.arch.sync_warp()
    if lane==0:
     _J(I+16+8*Q)
    _ck(F*37+lane,1023)
    _d5(Y+N*256,_aG(O[0]*gs,O[2]*gs))
    _d5(Y+N*256+32,_aG(O[1]*gs,O[3]*gs))
    F=F+1
    if((N&1)==1)|(N==Z-1):
     cute.arch.sync_warp()
     if lane==0:
      _J(I+32+8*(N>>1))
@cute.jit
def _yl(sb:Int32,warp:Int32,lane:Int32,tid:Int32,rbits:Int32,g0:Int32,g1:Int32,rot:Int32,y:Int64,pbits:Int32,mDbg:cute.Tensor,ONE:cutlass.Constexpr,xn:Int32):
 ak=sb+_s
 aj=ak+8*_aP
 ay=sb+_ej
 az=sb+_ig
 g=lane//4
 t=lane%4
 nr=_bZ(rbits)
 a5=_gW(rbits,cutlass.min(lane%8,nr-1)+1)>>3
 xa=sb+_gm+a5*_fB+(lane//8)*16
 ah=lane//16
 p0=_gW(rbits,ah+1)
 p1=_gW(rbits,ah+3)
 a7=y+(Int64(p0+_fC*((pbits>>(p0>>3))&1))*4096+(lane%16)*4)*4
 a8=y+(Int64(p1+_fC*((pbits>>(p1>>3))&1))*4096+(lane%16)*4)*4
 yw=sb+_mP+warp*(4*_fn)
 pz=_gW(rbits,1)
 yz=y+(Int64(pz+_fC*((pbits>>(pz>>3))&1))*4096+g)*4
 for i in cutlass.range_constexpr(_a*256//(_cG*4)):
  z=Int32(0)
  if const_expr(_s):
   z=cutlass.select_(((tid+_cG*i)%64)<32,Int32(-1),Int32(0))
  _x(az+(tid+_cG*i)*4,z)
 if const_expr(_s):
  for i in cutlass.range_constexpr(2*_gU//(_cG*4)):
   _x(sb+_cT+(tid+_cG*i)*4,Int32(-1))
 ap=_dg()
 aA=ap<<22
 if const_expr(_pi):
  aA=ap*264+4
 _h(sb+_s+16*_aP,Int32(0))
 if(warp==0)&(lane==0):
  _c6(mDbg,2)
 cute.arch.barrier(barrier_id=1,number_of_threads=_cG)
 Z=Int32(0)
 F=Int32(0)
 ph=Int32(0)
 I=Int32(0)
 am=Int32(0)
 ax=Int32(0)
 Q=sb+_s+8*(2*_aP+1)
 for p0 in cutlass.range(g0,g1,_a,unroll=1):
  pn=cutlass.min(g1-p0,Int32(_a))
  pe=pn
  for jx in cutlass.range(pn,unroll=1):
   if const_expr(ONE):
    if(xn!=0)&(jx==pn-1):
     _h(sb+_gV,Int32(0))
     if _n(sb+_kS)<0:
      pe=pn-1
    if jx<pe:
     O=cute.make_rmem_tensor((16,),Float32)
     O.fill(0.0)
     for s4 in cutlass.range_constexpr(4):
      _h(ak+8*F,ph)
      if const_expr(_s):
       if(Z==0)&(warp==0)&(lane==0):
        _c6(mDbg,3)
      u=ay+F*_av+warp*(2*_bb)
      wl=[]
      sl=[]
      for N in cutlass.range_constexpr(2):
       wl.append(_A(u+N*_bb+lane*16))
       sl.append(_dp(u+N*_bb+512+g*8))
      xb=xa+(16*s4+warp)*128
      bl=[_cW(xb),_cW(xb+64)]
      cute.arch.sync_warp()
      if lane==0:
       _J(aj+8*F)
      for N in cutlass.range_constexpr(2 if _s!=1 else 0):
       for V in cutlass.range_constexpr(4):
        a=_kp(wl[N][V],sl[N][V//2],ap,aA,V%2==1)
        b=bl[V//2]
        ao=8*N+4*(V%2)
        d=_c8(a,b[2*(V%2)],b[2*(V%2)+1],[O[ao+i]for i in range(4)])
        for i in cutlass.range_constexpr(4):
         O[ao+i]=d[i]
      Z=Z+1
      F=F+1
      if F==_aP:
       F=Int32(0)
       ph=ph^1
     ae=I&1
     if I>=2:
      _h(Q+16+8*ae,((I>>1)-1)&1)
     rd=sb+_cT+ae*_gU
     for N in cutlass.range_constexpr(2):
      _kq(rd+((warp*2+N)*32+lane)*16,*[O[8*N+i]+O[8*N+4+i]for i in range(4)])
     cute.arch.sync_warp()
     if lane==0:
      _J(Q+8*ae)
     I=I+1
   else:
    O=cute.make_rmem_tensor((16,),Float32)
    O.fill(0.0)
    for s4 in cutlass.range_constexpr(4):
     _h(ak+8*F,ph)
     if const_expr(_s):
      if(Z==0)&(warp==0)&(lane==0):
       _c6(mDbg,3)
     u=ay+F*_av+warp*(2*_bb)
     wl=[]
     sl=[]
     for N in cutlass.range_constexpr(2):
      wl.append(_A(u+N*_bb+lane*16))
      sl.append(_dp(u+N*_bb+512+g*8))
     xb=xa+(16*s4+warp)*128
     bl=[_cW(xb),_cW(xb+64)]
     cute.arch.sync_warp()
     if lane==0:
      _J(aj+8*F)
     for N in cutlass.range_constexpr(2 if _s!=1 else 0):
      for V in cutlass.range_constexpr(4):
       a=_kp(wl[N][V],sl[N][V//2],ap,aA,V%2==1)
       b=bl[V//2]
       ao=8*N+4*(V%2)
       d=_c8(a,b[2*(V%2)],b[2*(V%2)+1],[O[ao+i]for i in range(4)])
       for i in cutlass.range_constexpr(4):
        O[ao+i]=d[i]
     Z=Z+1
     F=F+1
     if F==_aP:
      F=Int32(0)
      ph=ph^1
    ae=I&1
    if I>=2:
     _h(Q+16+8*ae,((I>>1)-1)&1)
    rd=sb+_cT+ae*_gU
    for N in cutlass.range_constexpr(2):
     _kq(rd+((warp*2+N)*32+lane)*16,*[O[8*N+i]+O[8*N+4+i]for i in range(4)])
    cute.arch.sync_warp()
    if lane==0:
     _J(Q+8*ae)
    I=I+1
  if const_expr(not ONE):
   _h(Q+32,am&1)
  am=am+1
  if(warp==0)&(lane==0):
   _c6(mDbg,4)
  for qi in cutlass.range(_e,unroll=1):
   qg=(qi+rot)%_e
   ag=cute.make_rmem_tensor((16,),Float32)
   ag.fill(0.0)
   for gg in cutlass.range(0,pe,2,unroll=1):
    ng=pe-gg
    if const_expr(ONE):
     if qi==0:
      if const_expr(_s!=3):
       _h(Q+32+4*gg,(ax>>(gg>>1))&1)
      ax=ax^(Int32(1)<<(gg>>1))
    _h(ak+8*F,ph)
    u=ay+F*_av+warp*_bb
    wl=[]
    sl=[]
    bl=[]
    for gi in cutlass.range_constexpr(2):
     wl.append(_A(u+gi*(16*_bb)+lane*16))
     sl.append(_dp(u+gi*(16*_bb)+512+g*8))
     ib=az+(gg+gi)*256+g*32+t*4
     bl.append((_B(ib),_B(ib+16)))
    cute.arch.sync_warp()
    if lane==0:
     _J(aj+8*F)
    for gi in cutlass.range_constexpr(2 if _s!=1 else 0):
     if gi<ng:
      for q in cutlass.range_constexpr(4):
       a=_kp(wl[gi][q],sl[gi][q//2],ap,aA,q%2==1)
       d=_c8(a,bl[gi][0],bl[gi][1],[ag[4*q+i]for i in range(4)])
       for i in cutlass.range_constexpr(4):
        ag[4*q+i]=d[i]
    Z=Z+1
    F=F+1
    if F==_aP:
     F=Int32(0)
     ph=ph^1
   if const_expr(ONE):
    _ck(qi+8*rot+64*warp,127)
    aP=Int64(64*(qg*16+warp))*4
    if t==0:
     for q in cutlass.range_constexpr(4):
      for h in cutlass.range_constexpr(2):
       _ym(yz+aP+(16*q+8*h)*4,ag[4*q+2*h])
   else:
    cute.arch.sync_warp()
    for q in cutlass.range_constexpr(4):
     for i in cutlass.range_constexpr(4):
      n=2*t+i%2
      if n<nr:
       _ax(yw+n*_fn+(16*q+g+8*(i//2))*4,ag[4*q+i])
    cute.arch.sync_warp()
    _ck(qi+8*rot+64*warp,127)
    aM=64*(qg*16+warp)
    if ah<nr:
     f0=_A(yw+ah*_fn+(lane%16)*16)
     _le(a7+Int64(aM)*4,f0[0],f0[1],f0[2],f0[3])
    if ah+2<nr:
     f1=_A(yw+(ah+2)*_fn+(lane%16)*16)
     _le(a8+Int64(aM)*4,f1[0],f1[1],f1[2],f1[3])
 if(warp==0)&(lane==0):
  _c6(mDbg,5)
@cute.kernel
def _zs(mP:cute.Tensor,mLogits:cute.Tensor,mBias:cute.Tensor,mLs:cute.Tensor,mPnw:cute.Tensor,mGid:cute.Tensor,mW13:cute.Tensor,mW2:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mNw:cute.Tensor,mY:cute.Tensor,mTicket:cute.Tensor,mOut:cute.Tensor,mDbg:cute.Tensor,mUw:cute.Tensor,mUt:cute.Tensor,mCw:cute.Tensor,mPt:cute.Tensor,mS1:cute.Tensor,mBw:cute.Tensor,mO2:cute.Tensor,mS2:cute.Tensor,upmax:Int32,ub4:Int32,n_tok:Int32,eps:Float32,eps_pn:Float32,ONE:cutlass.Constexpr):
 _H()
 N,_,_=cute.arch.thread_idx()
 V,_,_=cute.arch.block_idx()
 Q=cute.arch.make_warp_uniform(cute.arch.warp_idx())
 F=cute.arch.lane_idx()
 pw=[_jO(_g(mPnw)+Int64(8*(h*_w+N%_w))*2)for h in range(2)]
 ap=Float32(0.0)
 if Q==0:
  ap=_d7(_g(mGs2)+Int64(F)*4)
 if N==0:
  _c6(mDbg,0)
  _vK(mDbg)
 pv=Int32(0)
 if F<n_tok:
  pv=_ge(_g(mTicket)+Int64(_e+F)*4)
 aE=cutlass.memory.SmemAllocator()
 ae=aE.allocate_array(Uint8,num_elems=_n8,byte_alignment=1024)
 O=ae.toint()
 Y=O+_s+16*_aP
 if N==0:
  for i in cutlass.range_constexpr(_aP):
   _L(O+_s+8*i,Int32(1))
   _L(O+_s+8*(_aP+i),Int32(_k))
  _L(Y,Int32(1))
  _L(O+_lF,Int32(1))
  _L(O+_lE,Int32(1))
  for i in cutlass.range_constexpr(2):
   _L(Y+8+8*i,Int32(_k))
   _L(Y+24+8*i,Int32(1))
  for i in cutlass.range_constexpr(_a//2 if ONE else 1):
   _L(Y+40+8*i,Int32(1))
  if const_expr(ONE):
   _L(O+_gV,Int32(1))
  cute.arch.mbarrier_init_fence()
 if Q<n_tok:
  aB=Int32(0)
  if const_expr(_ae):
   aB=_pw(_g(mTicket)+Int64(_hS*4),O+_ei,O+_el,O+_ek,Q,F,_s)
  if aB==0:
   am=cute.make_tensor(cute.recast_ptr(ae+_cT,dtype=Float32),cute.make_layout((_w,_e),stride=(1,_w)))
   aw=cute.make_tensor(cute.recast_ptr(ae+(_cT+_e*_w*4),dtype=Int32),cute.make_layout((_a,_e),stride=(1,_a)))
   rl=cute.make_layout((_e,_a),stride=(_a,1))
   _rd(_g(mTicket)+Int64(_tK*4),Int32(_w))
   _l3(mLogits,mBias,cute.make_tensor(cute.recast_ptr(ae+_ei,dtype=Int32),rl),cute.make_tensor(cute.recast_ptr(ae+_el,dtype=Float32),rl),cute.make_tensor(cute.recast_ptr(ae+_ek,dtype=Int32),rl),mLs,Q,F,aw[None,Q],am[None,Q],True)
 cute.arch.barrier()
 if(Q==_k)&(F==0):
  _t7(O,_g(mP),n_tok)
 aA=Int32(-1)
 if F<n_tok*_a:
  aA=_B(O+_ek+F*4)
  if(V==0)&(Q==0):
   _aU(_g(mGid)+Int64(F)*4,_B(O+_ei+F*4))
 I=cute.make_rmem_tensor((8,),Int32)
 _Ba(aA,n_tok,V,F,I)
 e=I[0]
 if const_expr(ONE):
  ah=I[2]
  ak=I[3]
  xn=Int32(0)
  al=Int32(0)
  ax=Int32(0)
  Z=_w//I[4]
  if(Z<_a)&(_w-Z*I[4]>0)&(e>=0):
   ah=I[6]*Z
   ak=ah+Z+1
   xn=Int32(1)
   al=Z*I[4]
   ax=_w-Z*I[4]
 ag=_aL(cutlass.select_(pv!=0,Int32(1),Int32(0)))
 if(e>=0)&(Q<_k):
  for t in cutlass.range(n_tok,unroll=1):
   au=(I[1]>>(8*t))&0xFF
   if au!=0:
    aq=(I[5]>>(8*t))&0xFF
    nc=I[4]*_bZ(aq)
    aC=_bZ(aq&((Int32(1)<<_gW(au,1))-1))*I[4]+I[6]
    ob=1-((ag>>t)&1)
    zb=_g(mY)+Int64(ob*_fC+8*t)*(4096*4)
    for q in cutlass.range(aC+nc*N,8192,nc*_cG,unroll=1):
     _fb(zb+Int64(q)*16,Int32(0),Int32(0),Int32(0),Int32(0))
 if Q==_k:
  if const_expr(ONE and _ae):
   if(e<0)&(F==0):
    _ub(O,Int32(0),Int32(0),_g(mUw),_g(mUt),upmax,V)
  if e>=0:
   if F==0:
    _c6(mDbg,1)
    if const_expr(ONE):
     _xu(O,_g(mW13),_g(mW2),e,ah,ak,I[6]%_e,xn,al,ax,_g(mTicket)+Int64(2*_e+e)*4,mDbg,_g(mP),n_tok,_g(mUw),_g(mUt),upmax,V)
 elif Q==_k+1:
  if const_expr(_ae):
   _nb(_g(mTicket)+Int64(_hS*4),O+_ei,O+_el,O+_ek,n_tok*_a,F,V,_e*_a,_ad,_s,True)
  if e>=0:
   if const_expr(ONE):
    _yn(O,F,ah,ak,mGs13[e],xn)
 else:
  if Q==0:
   _x(O+_a0+F*4,I[7])
   wv=Float32(0.0)
   if F<n_tok*_a:
    wv=_aa(O+_el+F*4)
   _ax(O+_aM+F*4,wv)
   _ax(O+_jI+F*4,ap)
  aG=[_gX(_g(mNw)+Int64(4*N+2048*c)*4)for c in range(2)]
  if e<0:
   cute.arch.griddepcontrol_wait()
   cute.arch.griddepcontrol_launch_dependents()
  if e>=0:
   if const_expr(_s):
    if(e<0)&(N==0):
     _t7(O,_g(mP),n_tok)
   if const_expr(_s==0):
    _h(Y,Int32(0))
   _sh(O+_gm,O+_l1,pw,N,V*64+N,n_tok,(Int32(1)<<n_tok)-1,eps_pn,_fB,_s)
   if const_expr(_s==0):
    cute.arch.barrier(barrier_id=1,number_of_threads=_cG)
   if const_expr(_s):
    if V==0:
     aj=_g(mDbg)
     if N<32:
      _aU(aj+Int64(N)*4,_B(O+_ei+N*4))
      _aU(aj+Int64(32+N)*4,_B(O+_el+N*4))
      _aU(aj+Int64(64+N)*4,_B(O+_ek+N*4))
     for r in cutlass.range(n_tok,unroll=1):
      v=_A(O+_gm+r*_fB+N*16)
      for i in cutlass.range_constexpr(4):
       _aU(aj+Int64(1024+r*8192+N*16+4*i),v[i])
  if e>=0:
   if const_expr(ONE):
    _yl(O,Q,F,N,I[1],ah,ak,I[6]%_e,_g(mY),ag,mDbg,ONE,xn)
   if const_expr(_s!=3):
    _ck(V*8+Q,2047)
    cute.arch.barrier(barrier_id=1,number_of_threads=_cG)
    if N==0:
     _c6(mDbg,12)
    if N<_e:
     if((I[1]>>(8*N))&0xFF)!=0:
      _a_(_g(mTicket)+Int64(N)*4,Int32(1))
    if N==0:
     _c6(mDbg,6)
  if V<_c:
   _DF(O,N,Q,F,V,I[4],I[5],ag,aG,_g(mY),_g(mTicket),_g(mUt),upmax,ub4,_g(mCw),_g(mPt),_g(mS1),_g(mBw),_g(mO2),_g(mS2),mDbg)
@cute.jit
def _zt(mP:cute.Tensor,mLogits:cute.Tensor,mBias:cute.Tensor,mLs:cute.Tensor,mPnw:cute.Tensor,mGid:cute.Tensor,mW13:cute.Tensor,mW2:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mNw:cute.Tensor,mY:cute.Tensor,mTicket:cute.Tensor,mOut:cute.Tensor,mDbg:cute.Tensor,mUw:cute.Tensor,mUt:cute.Tensor,mCw:cute.Tensor,mPt:cute.Tensor,mS1:cute.Tensor,mBw:cute.Tensor,mO2:cute.Tensor,mS2:cute.Tensor,upmax:Int32,ub4:Int32,n_tok:Int32,eps:Float32,eps_pn:Float32,stream,ONE:cutlass.Constexpr):
 _zs(mP,mLogits,mBias,mLs,mPnw,mGid,mW13,mW2,mGs13,mGs2,mNw,mY,mTicket,mOut,mDbg,mUw,mUt,mCw,mPt,mS1,mBw,mO2,mS2,upmax,ub4,n_tok,eps,eps_pn,ONE).launch(use_pdl=True,grid=(_ad,1,1),block=(_qp,1,1),smem=_n8,stream=stream)
def _d1_a1__compile_all():
 fake=cute.runtime.make_fake_tensor
 n=cute.sym_int
 F=lambda dt,align=4:fake(dt,(n(),),stride=(1,),assumed_align=align)
 I=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
 return{N:cute.compile(_zt,F(BFloat16,16),F(Float32,16),F(Float32),F(Int32),F(BFloat16,16),F(Int32),F(Uint8,16),F(Uint8,16),F(Float32),F(Float32),F(Float32,16),F(Float32,16),F(Int32),F(BFloat16,16),F(Int64,8),F(Uint8,16),F(Int32,16),F(Int32,16),F(Float32,16),F(Float32,16),F(Float32,16),F(BFloat16,16),F(Float32,16),Int32(1),Int32(0),Int32(1),Float32(_ai),Float32(_at),I,O,options="--enable-tvm-ffi")for N,O in(("one",True),)}
def _Ca(state:dict)->dict:
 assert not _l2
 F=state["ab"]["w13"].device
 return{"y":torch.zeros(2*_fC*_o,dtype=torch.float32,device=F),"ticket":torch.cat([_og(2*_e+_l,_hS,_e*_a,_s,F),torch.zeros(2,dtype=torch.int32,device=F)]),"dbg":torch.zeros(_ad*_k,dtype=torch.int64,device=F),"fns":_d1_a1__compile_all(),}
def _DU(data:_e9,state:dict)->torch.Tensor:
 raise RuntimeError("d1_a1 routes and norms itself: the layer calls _d1_front_call")
_qM=(_k+2)*32
_eC=_k*32
_co=6
_pG=600
_d_=32*_bb
_pF=4*_d_
_nh=16*_bb
_dr=9
_bB=_dr*_a
_g1=2*4096+16
_oj=_k*2*32*16
_iR=20*4
_hZ=_s+_co*_d_
_dC=_hZ+_dr*_g1
_ss=_dC+2048
_im=_dC+2*_oj
_ni=_im+_l*256
_cs=_ni+(0 if _ae else _k*_a*_iR)
_gs=16*_co
_cu=_cs+_gs+72
_fu=_cu+_e*32
_i2=_fu+16
_jW=_i2+128
_sr=_jW+128
_ct=_sr+32
_eI=_ct+_bB*4
_fv=_eI+_bB*4
_eV=_fv+_k*32*4
_eW=_eV+_bB*4
_l5=_eW+_bB*4
_ok=_l5+_dr*8*4
_gt=(_dr+1)//2*2
_pH=20
@dsl_user_op
def _AO(v:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.i32()]*2),[_i(v,Int32)],"{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $2, 0xffffffff;\n\tpopc.b32 $1, m;\n\t""mov.u32 l, %lanemask_lt;\n\tand.b32 m, m, l;\n\tpopc.b32 $0, m;\n\t}","=r,=r,r",side_effects=True)
 return _au(F,Int32,2)
@dsl_user_op
def _u6(*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[],"mov.u32 $0, %lanemask_lt;","=r",side_effects=True))
@cute.jit
def _st(a:Int32,v:Int32)->Int32:
 r=cutlass.select_(v==1,Int32(65536),Int32(32768))
 for d in cutlass.range_constexpr(3,9):
  r=cutlass.select_(v==d,Int32(-(-65536//d)),r)
 return(a*r)>>16
@dsl_user_op
def _h0(a:Int32,b:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(a,Int32),_i(b,Int32)],"div.u32 $0, $1, $2;","=r,r,r"))
@cute.jit
def _zZ(mask:Int32)->Int32:
 return _bZ((mask&(Int32(0)-mask))-Int32(1))
@cute.jit
def _zV(dst:Int32,src:Int64,nbytes:Int32,mbar:Int32,pol:Int64):
 if const_expr(_ae>=0):
  cute.arch.inline_ptx("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [{$r0}], [{$r1}], {$r2}, ""[{$r3}], {$r4};",read_only_args=[dst,src,nbytes,mbar,pol])
 else:
  _a3(dst,src,nbytes,mbar)
@cute.jit
def _xQ(dst:Int64,src:Int32,nbytes:Int32):
 cute.arch.inline_ptx("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [{$r0}], [{$r1}], {$r2};",read_only_args=[dst,src,nbytes])
@cute.jit
def _u5():
 cute.arch.inline_ptx("cp.async.bulk.commit_group;",read_only_args=[])
@cute.jit
def _rJ():
 cute.arch.inline_ptx("fence.proxy.async.global;",read_only_args=[])
@cute.jit
def _l6(mDbg:cute.Tensor,ev:cutlass.Constexpr,v:Int64):
 if const_expr(_s):
  F,_,_=cute.arch.block_idx()
  cute.arch.inline_ptx("st.global.u64 [{$r0}], {$r1};",read_only_args=[_g(mDbg)+(Int64(F)*_pH+ev)*8,v])
@cute.jit
def _aD(mDbg:cute.Tensor,ev:cutlass.Constexpr):
 if const_expr(_s):
  _l6(mDbg,ev,_s5())
@cute.jit
def _zW(sb:Int32,lane:Int32,info:cute.Tensor):
 F=Int32(0)
 for w in cutlass.range_constexpr(_k):
  F=F+_B(sb+_fv+(w*32+lane)*4)
 I=F
 for d in cutlass.range_constexpr(5):
  b=_eS(I,Int32(1<<d))
  if lane>=(1<<d):
   I=I+b
 info[0]=F
 info[1]=(F+(_a-1))//_a
 info[2]=I-F
@cute.jit
def _z1(sb:Int32,tid:Int32,warp:Int32,idv:Int32,rank:Int32,info:cute.Tensor):
 I=_aR(Int32(-1),info[2],idv&31)
 if(idv>=0)&(idv<_l):
  F=Int32(0)
  for w in cutlass.range(warp,unroll=1):
   F=F+_B(sb+_fv+(w*32+idv)*4)
  _x(sb+_eI+(I+F+rank)*4,tid)
@cute.jit
def _xR(sb:Int32,lane:Int32,cta:Int32,info:cute.Tensor):
 aJ=info[0]
 nt=info[1]
 az=info[2]
 aM=nt==1
 am=_aL(cutlass.select_(aM,Int32(1),Int32(0)))
 g1=_bZ(am)*_w
 aH=_aL(cutlass.select_(nt>1,Int32(1),Int32(0)))
 m=Int32(0)
 F=Int32(1)
 t=cta
 j=Int32(0)
 Z=Int32(0)
 Y=Int32(0)
 s0=(g1*cta)//_ad
 s1=(g1*(cta+1))//_ad
 if aH!=0:
  nv=[_bZ(_aL(cutlass.select_(nt==v,Int32(1),Int32(0))))for v in range(2,9)]
  wm=Int32(0)
  for v in cutlass.range_constexpr(2,9):
   wm=wm+v*_w*nv[v-2]
  l0=cutlass.max((wm+g1+(_ad-1))//_ad,Int32(1))
  lc=cutlass.select_(lane==31,Int32(_w),l0+lane)
  kc=[_h0(_w*nv[v-2]+lc-1,lc)for v in range(2,9)]
  ak=Int32(0)
  for v in cutlass.range_constexpr(2,9):
   ak=ak+v*kc[v-2]
  ap=_zZ(_aL(cutlass.select_(ak<=_ad,Int32(1),Int32(0))))
  aq=_aR(Int32(-1),lc,ap)
  kv=[_aR(Int32(-1),kc[v-2],ap)for v in range(2,9)]
  for v in cutlass.range_constexpr(2,9):
   m=m+v*kv[v-2]
  aj=cutlass.min(m*aq-wm,g1)
  gb=m
  gk=Int32(1)
  pw=wm
  Q=Int32(0)
  an=Int32(0)
  for v in cutlass.range_constexpr(2,9):
   al=(cta>=Q)&(cta<Q+v*kv[v-2])
   F=cutlass.select_(al,Int32(v),F)
   gb=cutlass.select_(al,Q,gb)
   gk=cutlass.select_(al,kv[v-2],gk)
   pw=cutlass.select_(al,an,pw)
   Q=Q+v*kv[v-2]
   an=an+v*_w*nv[v-2]
  t=_st(cta-gb,F)
  j=cta-gb-t*F
  g=_bZ(_aL(cutlass.select_(nt==F,Int32(1),Int32(0))))*_w
  Z=_h0(g*t,gk)
  Y=_h0(g*(t+1),gk)
  aW=pw+F*Z+j*(Y-Z)
  rr=cutlass.max(_ad-m,Int32(1))
  c2=cta-m
  ay=g1-aj
  s0=cutlass.select_(F>1,cutlass.min(cta*aq-aW,aj),aj+_h0(ay*c2,rr))
  s1=cutlass.select_(F>1,cutlass.min(s0+aq-(Y-Z),aj),aj+_h0(ay*(c2+1),rr))
  Z=cutlass.select_(F>1,Z,Int32(0))
  Y=cutlass.select_(F>1,Y,Int32(0))
 lt=_u6()
 ag=(nt==F)&(F>1)
 N=_bZ(_aL(cutlass.select_(ag,Int32(1),Int32(0)))&lt)
 aw=Z//_w
 nm=cutlass.select_(Y>Z,(Y-1)//_w-aw+1,Int32(0))
 I=ag&(N>=aw)&(N*_w<Y)
 O=_bZ(am&lt)
 aK=s0//_w
 aL=aM&(s0<s1)&(O>=aK)&(O*_w<s1)
 k=cutlass.select_(I,N-aw,nm+O-aK)
 i=cutlass.select_(I,N,O)
 ga=cutlass.max(cutlass.select_(I,Z,s0)-i*_w,Int32(0))
 aS=_aL(cutlass.select_(I|aL,Int32(1),Int32(0)))
 if I|aL:
  gz=cutlass.min(cutlass.select_(I,Y,s1)-i*_w,Int32(_w))
  ae=(gz-ga+(_l-1))//_l
  pb=_st(gz-ga,ae)
  sg=sb+_cu+k*32
  _x(sg,lane)
  _x(sg+4,ga)
  _x(sg+8,gz)
  _x(sg+12,cutlass.select_(I,cutlass.min(aJ-j*_a,Int32(_a)),aJ))
  _x(sg+16,cutlass.select_(I,az+j*_a,az))
  _x(sg+20,ae)
  _x(sg+24,pb)
  _x(sg+28,gz-ga-pb*ae)
 if lane==0:
  _x(sb+_fu,_bZ(aS))
  _x(sb+_fu+4,cutlass.select_(F>1,t,cta)%_e)
@cute.jit
def _rK(sb:Int32,rs:cute.Tensor,src:Int64,nb:Int32,key:Int32,pol:Int64):
 I=sb+_cs
 O=I+8*_co
 N=rs[0]
 F=rs[1]
 Q=rs[2]
 _ck(key,255)
 if const_expr(_pG>0):
  if N==1:
   _bK(Int32(_pG))
 if(N>=_aq)&(N<_co):
  _h(I+8*(N-_aq),Int32(0))
 _h(O+8*F,Q^1)
 V=sb+_s+F*_d_
 _ac(I+8*F,nb)
 if const_expr(_s==2):
  _e_(I+8*F,nb)
 else:
  _zV(V,src,nb,I+8*F,pol)
 F=F+1
 if F==_co:
  F=Int32(0)
  Q=Q^1
 rs[0]=N+1
 rs[1]=F
 rs[2]=Q
@cute.jit
def _pI(sb:Int32,x:Int64,nseg:Int32,n_tok:Int32):
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 F=Int32(0)
 for s in cutlass.range(nseg,unroll=1):
  N=sb+_cu+s*32
  O=_B(N+16)
  for j in cutlass.range(_B(N+12),unroll=1):
   F=F|(Int32(1)<<(_B(sb+_eI+(O+j)*4)>>3))
 if const_expr(_s):
  F=(Int32(1)<<n_tok)-1
 I=sb+_cs+_gs
 _ac(I,_bZ(F)*8192)
 for t in cutlass.range(n_tok,unroll=1):
  if((F>>t)&1)!=0:
   _a3(sb+_hZ+t*_g1,x+Int64(t)*8192,Int32(8192),I)
@cute.jit
def _yO(sb:Int32,w13:Int64,w2:Int64,x:Int64,nseg:Int32,rot:Int32,mDbg:cute.Tensor,n_tok:Int32):
 _aD(mDbg,17)
 al=sb+_cs+_gs
 ae=_qq()
 I=cute.make_rmem_tensor((3,),Int32)
 I[0]=Int32(0)
 I[1]=Int32(0)
 I[2]=Int32(0)
 Y=Int32(0)
 for s in cutlass.range(nseg,unroll=1):
  Q=sb+_cu+s*32
  e=_B(Q)
  ga=_B(Q+4)
  nr=_B(Q+12)
  ro=_B(Q+16)
  O=_B(Q+20)
  N=_B(Q+24)
  F=_B(Q+28)
  aj=4*(O*N+F)+4*(F*((N+2)//2)+(O-F)*((N+1)//2))
  pf=cutlass.select_(s+1<nseg,I[0]+cutlass.max(aj-_co,Int32(1)),Int32(-1))
  V=ga
  ah=w13+Int64(e)*_w*_pF
  for k in cutlass.range(O,unroll=1):
   Z=N+cutlass.select_(k<F,Int32(1),Int32(0))
   for i in cutlass.range(Z*4,unroll=1):
    if(Y==0)&(I[0]>=_s):
     _pI(sb,x,nseg,n_tok)
     Y=Int32(1)
    _rK(sb,I,ah+Int64(V)*_pF+Int64(i)*_d_,Int32(_d_),I[0]+V,ae)
    if I[0]==1:
     _aD(mDbg,1)
   for qi in cutlass.range(_e,unroll=1):
    ak=w2+(Int64(e)*_e+Int64((qi+rot)%_e))*_w*_nh
    for gg in cutlass.range(0,Z,2,unroll=1):
     if(Y==0)&(I[0]>=_s):
      _pI(sb,x,nseg,n_tok)
      Y=Int32(1)
     _rK(sb,I,ak+Int64(V+gg)*_nh,cutlass.min(Z-gg,Int32(2))*_nh,I[0]+gg,ae)
   V=V+Z
 if Y==0:
  _pI(sb,x,nseg,n_tok)
@cute.jit
def _z0(sb:Int32,lane:Int32,nseg:Int32):
 N=sb+_cs+_gs+16
 rb=lane//16
 g=(lane%16)//2
 t=lane%2
 f=8*rb+g
 ah=sb+_dC+(rb*32+4*g+t)*16
 ak=sb+_im+(2*t)*32+f*2
 F=Int32(0)
 for s in cutlass.range(nseg,unroll=1):
  Y=sb+_cu+s*32
  I=_aa(sb+_i2+_B(Y)*4)
  an=_B(Y+12)>4
  ag=_B(Y+20)
  aj=_B(Y+24)
  ae=_B(Y+28)
  for k in cutlass.range(ag,unroll=1):
   pn=aj+cutlass.select_(k<ae,Int32(1),Int32(0))
   for jx in cutlass.range(pn,unroll=1):
    O=F&1
    _h(N+8*O,(F>>1)&1)
    Z=ak+jx*256
    Q=[Float32(0.0)]*4
    for w in cutlass.range_constexpr(_k):
     q=_A(ah+w*2048+O*1024)
     Q=[Q[i]+_bu(q[i])for i in range(4)]
    h0=_aG(Q[0]*I,Q[2]*I)
    h1=_aG(Q[1]*I,Q[3]*I)
    if an:
     V=[Float32(0.0)]*4
     for w in cutlass.range_constexpr(_k):
      q=_A(ah+w*2048+O*1024+32)
      V=[V[i]+_bu(q[i])for i in range(4)]
     _d5(Z+128,_aG(V[0]*I,V[2]*I))
     _d5(Z+160,_aG(V[1]*I,V[3]*I))
    cute.arch.sync_warp()
    if lane==0:
     _J(N+16+8*O)
    _d5(Z,h0)
    _d5(Z+32,h1)
    F=F+1
   cute.arch.sync_warp()
   if lane==0:
    _J(N+32)
@cute.jit
def _sh(sx:Int32,wsum:Int32,pw,tid:Int32,key:Int32,n_tok:Int32,need:Int32,eps:Float32,XROW:cutlass.Constexpr,RC:cutlass.Constexpr):
 ae=tid//_w
 lt=tid%_w
 w8=lt//32
 ah=tid%32
 for t0 in cutlass.range(0,n_tok,2,unroll=1):
  t=t0+ae
  if(t<n_tok)&(((need>>t)&1)!=0):
   xv=[_A(sx+t*XROW+(8*(h*_w+lt))*2)for h in range(2)]
   F=[]
   for h in cutlass.range_constexpr(2):
    for O in cutlass.range_constexpr(4):
     lo,hi=_bA(xv[h][O])
     F.append(lo)
     F.append(hi)
   I=[cute.math.fma(F[2*j],F[2*j],F[2*j+1]*F[2*j+1])for j in range(8)]
   s=((I[0]+I[1])+(I[2]+I[3]))+((I[4]+I[5])+(I[6]+I[7]))
   for Q in(16,8,4,2,1):
    s=s+cute.arch.shuffle_sync_bfly(s,offset=Q)
   if ah==0:
    _ax(wsum+(t*8+w8)*4,s)
   if ae==0:
    cute.arch.barrier(barrier_id=2,number_of_threads=_w)
   else:
    cute.arch.barrier(barrier_id=3,number_of_threads=_w)
   N=[_aa(wsum+(t*8+i)*4)for i in range(8)]
   Z=((N[0]+N[4])+(N[2]+N[6]))+((N[1]+N[5])+(N[3]+N[7]))
   Y=cute.math.rsqrt(Z*(1.0/_o)+eps,fastmath=True)
   if const_expr(RC):
    _bK((((key+t*7)*Int32(-1640531535))>>7)&2047)
   for h in cutlass.range_constexpr(2):
    V=[]
    for O in cutlass.range_constexpr(4):
     w0,w1=_bA(pw[h][O])
     V.append(_ah((F[8*h+2*O]*Y)*w0,(F[8*h+2*O+1]*Y)*w1))
    _dU(sx+t*XROW+(8*(h*_w+lt))*2,V[0],V[1],V[2],V[3])
@dsl_user_op
def _Bq(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.i32()]*2),[_i(addr,Int64)],"{ .reg .b64 t; ld.relaxed.gpu.global.b64 t, [$2]; mov.b64 {$0, $1}, t; }","=r,=r,l",side_effects=True)
 return _au(F,Int32,2)
@dsl_user_op
def _sg(addr:Int64,a:Int32,b:Int32,*,loc=None,ip=None):
 llvm.inline_asm(None,[_i(addr,Int64),_i(a,Int32),_i(b,Int32)],"{ .reg .b64 t; mov.b64 t, {$1, $2}; st.relaxed.gpu.global.b64 [$0], t; }","l,r,r,~{memory}",has_side_effects=True,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT)
@dsl_user_op
def _zN(*,loc=None,ip=None):
 llvm.inline_asm(None,[],"fence.acq_rel.gpu;","~{memory}",has_side_effects=True,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT)
@dsl_user_op
def _AJ(addr:Int64,v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(addr,Int64),_i(v,Int32)],"atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;","=r,l,r",side_effects=True))
@cute.jit
def _pw(base:Int64,sgid:Int32,swts:Int32,sloc:Int32,t:Int32,lane:Int32,NOCHK:cutlass.Constexpr)->Int32:
 w=_Bq(base+Int64(t*8+lane%8)*8)
 I=((w[0]>>16)==1)&(w[1]<0)
 if const_expr(NOCHK):
  I=lane>=0
 F=Int32(0)
 if cute.arch.vote_all_sync(I):
  F=Int32(1)
  if lane<8:
   _x(sgid+(t*8+lane)*4,(w[0]>>8)&255)
   _x(swts+(t*8+lane)*4,w[1]&0x7FFFFFFF)
   _x(sloc+(t*8+lane)*4,w[0]&255)
 return F
@cute.jit
def _nb(base:Int64,sgid:Int32,swts:Int32,sloc:Int32,npair:Int32,lane:Int32,cta:Int32,NP:cutlass.Constexpr,SMS:cutlass.Constexpr,RC:cutlass.Constexpr,RPR:cutlass.Constexpr=False):
 if const_expr(RC):
  _bK((((cta*32+lane)*Int32(-1640531535))>>7)&4095)
 for O in cutlass.range_constexpr(2 if RC else 1):
  if const_expr(O==1):
   _bK(Int32(2048))
  for i in cutlass.range_constexpr((NP+31)//32):
   k=lane+32*i
   I=k<npair
   if const_expr(RC):
    I=I&((k&1)==O)
   if I:
    Z=Int32(0x10000)|(_B(sgid+k*4)<<8)|_B(sloc+k*4)
    _sg(base+Int64(k)*8,Z,_B(swts+k*4)|Int32(-2147483648))
 _zN()
 cute.arch.sync_warp()
 F=Int32(0)
 if lane==0:
  F=_AJ(base+Int64(NP)*8,Int32(1))
 F=cute.arch.shuffle_sync(F,0)
 if F==SMS-1:
  for i in cutlass.range_constexpr((NP+31)//32):
   k=lane+32*i
   if k<NP:
    Q=Int32(0)
    V=Int32(0)
    if const_expr(RC):
     h=(k+1)*Int32(-1640531535)
     Q=(h&0xFFFF)|0x20000
     V=(h>>1)&0x7FFFFFFF
    _sg(base+Int64(k)*8,Q,V)
  if lane==0:
   _aU(base+Int64(NP)*8,Int32(0))
   if const_expr(RPR):
    _aU(base+Int64(NP)*8+8,Int32(0))
def _og(n:int,rmb:int,npair:int,rc:int,dev)->torch.Tensor:
 t=torch.zeros(rmb+2*npair+2,dtype=torch.int32,device=dev)
 assert n<=rmb and rmb%2==0
 if rc:
  r=torch.randint(0,2**31-1,(2*npair,),generator=torch.Generator().manual_seed(7),dtype=torch.int64)
  r[0::2]=(r[0::2]&0xFFFF)|0x20000
  r[1::2]=r[1::2]&0x7FFFFFFF
  t[rmb:rmb+2*npair]=r.to(torch.int32).to(dev)
 return t
@cute.jit
def _yN(sb:Int32,warp:Int32,lane:Int32,tid:Int32,nseg:Int32,rot:Int32,y:Int64,mDbg:cute.Tensor):
 ah=sb+_cs
 ak=ah+8*_co
 an=sb+_cs+_gs
 ay=sb+_s
 al=sb+_im
 Z=an+16
 g=lane//4
 t=lane%4
 fr=lane%8
 yw=sb+_ni+warp*(_a*_iR)
 if const_expr(_s):
  for i in cutlass.range_constexpr(_l*256//(_eC*4)):
   _x(al+(tid+_eC*i)*4,Int32(-1))
  for i in cutlass.range_constexpr(2*_oj//(_eC*4)):
   _x(sb+_dC+(tid+_eC*i)*4,Int32(-1))
  if const_expr(not _ae):
   for i in cutlass.range_constexpr(_a*_iR//128):
    _x(yw+(lane+32*i)*4,Int32(-1))
 au=_dg()
 aF=au*264+4
 ag=Int32(0)
 F=Int32(0)
 ph=Int32(0)
 I=Int32(0)
 N=Int32(0)
 for s in cutlass.range(nseg,unroll=1):
  sg=sb+_cu+s*32
  nr=_B(sg+12)
  ro=_B(sg+16)
  pf=_B(sb+_eI+(ro+cutlass.min(fr,nr-1))*4)
  xa=sb+_hZ+(pf>>3)*_g1+(lane//8)*16
  yq=y+(Int64(pf)*4096+(lane//8)*4)*4
  yr=y+Int64(_B(sb+_eI+(ro+cutlass.min(lane,nr-1))*4))*16384
  if const_expr(_s):
   if(s==1)&(warp==0)&(lane==0):
    _aD(mDbg,18)
  if(s==0)&(warp==0)&(lane==0):
   _aD(mDbg,2)
  am=_B(sg+20)
  aI=_B(sg+24)
  aC=_B(sg+28)
  for k in cutlass.range(am,unroll=1):
   pn=aI+cutlass.select_(k<aC,Int32(1),Int32(0))
   for jx in cutlass.range(pn,unroll=1):
    ae=cute.make_rmem_tensor((16,),Float32)
    ae.fill(0.0)
    for s4 in cutlass.range_constexpr(4):
     _h(ah+8*F,ph)
     if const_expr(_s):
      if(ag==0)&(warp==0)&(lane==0):
       _aD(mDbg,3)
      if(s==1)&(k==0)&(jx==0)&(s4==0)&(warp==0)&(lane==0):
       _aD(mDbg,19)
     u=ay+F*_d_+warp*(2*_bb)
     wl=[]
     sl=[]
     for V in cutlass.range_constexpr(2):
      wl.append(_A(u+V*_bb+lane*16))
      sl.append(_dp(u+V*_bb+512+g*8))
     xb=xa+(16*s4+warp)*128
     bl=[_cW(xb),_cW(xb+64)]
     cute.arch.sync_warp()
     if lane==0:
      _J(ak+8*F)
     for V in cutlass.range_constexpr(2 if _s!=1 else 0):
      for ks in cutlass.range_constexpr(4):
       a=_i8(wl[V][ks],sl[V][ks//2],au,aF,ks%2==1)
       b=bl[ks//2]
       ao=8*V+4*(ks%2)
       d=_c8(a,b[2*(ks%2)],b[2*(ks%2)+1],[ae[ao+i]for i in range(4)])
       for i in cutlass.range_constexpr(4):
        ae[ao+i]=d[i]
     ag=ag+1
     F=F+1
     if F==_co:
      F=Int32(0)
      ph=ph^1
    aw=I&1
    if I>=2:
     _h(Z+16+8*aw,((I>>1)-1)&1)
    if const_expr(_ae):
     if jx==0:
      _fO()
      cute.arch.sync_warp()
    rd=sb+_dC+warp*2048+aw*1024
    for V in cutlass.range_constexpr(2):
     _kq(rd+(V*32+lane)*16,*[ae[8*V+i]+ae[8*V+4+i]for i in range(4)])
    cute.arch.sync_warp()
    if lane==0:
     _J(Z+8*aw)
    I=I+1
   if k==am-1:
    if lane==0:
     _J(an+8)
   _h(Z+32,N&1)
   N=N+1
   if const_expr(_s):
    if(warp==0)&(lane==0):
     _aD(mDbg,4)
   for qi in cutlass.range(_e,unroll=1):
    qg=(qi+rot)%_e
    Q=cute.make_rmem_tensor((16,),Float32)
    Q.fill(0.0)
    for gg in cutlass.range(0,pn,2,unroll=1):
     ng=pn-gg
     _h(ah+8*F,ph)
     u=ay+F*_d_+warp*_bb
     wl=[]
     sl=[]
     bl=[]
     for Y in cutlass.range_constexpr(2):
      wl.append(_A(u+Y*(16*_bb)+lane*16))
      sl.append(_dp(u+Y*(16*_bb)+512+g*8))
      ib=al+(gg+Y)*256+g*32+t*4
      bl.append((_B(ib),_B(ib+16)))
     cute.arch.sync_warp()
     if lane==0:
      _J(ak+8*F)
     for Y in cutlass.range_constexpr(2 if _s!=1 else 0):
      if Y<ng:
       for q in cutlass.range_constexpr(4):
        a=_i8(wl[Y][q],sl[Y][q//2],au,aF,q%2==1)
        d=_c8(a,bl[Y][0],bl[Y][1],[Q[4*q+i]for i in range(4)])
        for i in cutlass.range_constexpr(4):
         Q[4*q+i]=d[i]
     ag=ag+1
     F=F+1
     if F==_co:
      F=Int32(0)
      ph=ph^1
    _ck(qi+8*rot+64*warp,127)
    aG=64*(qg*16+warp)
    if const_expr(_ae):
     aH=sb+_dC+warp*2048
     _fO()
     cute.arch.sync_warp()
     for q in cutlass.range_constexpr(4):
      for i in cutlass.range_constexpr(4):
       _ax(aH+(2*t+i%2)*256+(16*q+g+8*(i//2))*4,Q[4*q+i])
     _eR()
     cute.arch.sync_warp()
     if lane<nr:
      if const_expr(_s!=4):
       _xQ(yr+Int64(aG)*4,aH+lane*256,Int32(256))
      _u5()
    else:
     for q in cutlass.range_constexpr(4):
      cute.arch.sync_warp()
      for i in cutlass.range_constexpr(4):
       _ax(yw+(2*t+i%2)*_iR+(g+8*(i//2))*4,Q[4*q+i])
      cute.arch.sync_warp()
      if fr<nr:
       f0=_A(yw+fr*_iR+(lane//8)*16)
       if const_expr(_s!=4):
        _le(yq+Int64(aG+16*q)*4,f0[0],f0[1],f0[2],f0[3])
 if const_expr(_ae):
  _gq()
  _rJ()
 if(warp==0)&(lane==0):
  _aD(mDbg,5)
@cute.jit
def _yM(ssw:Int32,gs2:Int32,ids8:Int32,cwt:Int32,tid:Int32,warp:Int32,lane:Int32,t:Int32,pm:Int32,y:Int64,out:Int64,nwv,eps:Float32,mDbg:cute.Tensor):
 Y=lane%8
 V=_aa(gs2+(_n(ids8+Y*4)&31)*4)
 wg=_aa(cwt+Y*4)*V
 v=cute.make_rmem_tensor((64,),Float32)
 v.fill(0.0)
 for k in cutlass.range_constexpr(8):
  if((pm>>k)&1)!=0:
   for c in cutlass.range_constexpr(2):
    q=_jJ(y+(Int64(8*t+k)*4096+4*tid+2048*c)*4)
    for i in cutlass.range_constexpr(4):
     v[8*k+4*c+i]=q[i]
 for k in cutlass.range_constexpr(8):
  if((pm>>k)&1)!=0:
   for c in cutlass.range_constexpr(2):
    _fb(y+(Int64(8*t+k)*4096+4*tid+2048*c)*4,Int32(0),Int32(0),Int32(0),Int32(0))
 for k in cutlass.range_constexpr(8):
  if((pm>>k)&1)!=0:
   Q=Float32(0.0)
   for c in cutlass.range_constexpr(2):
    for i in cutlass.range_constexpr(4):
     u=v[8*k+4*c+i]*nwv[c][i]
     Q=Q+u*u
   for m in cutlass.range_constexpr(5):
    Q=Q+_f(Q,Int32(16>>m))
   if lane==0:
    _ax(ssw+(warp*8+k)*4,Q)
 if tid==0:
  _aD(mDbg,9)
 cute.arch.barrier(barrier_id=1,number_of_threads=_eC)
 p=[_aa(ssw+(w*8+Y)*4)for w in range(_k)]
 for h in cutlass.range_constexpr(4):
  p=[p[2*i]+p[2*i+1]for i in range(len(p)//2)]
 ag=p[0]
 ae=wg*_fa(ag*V*V*(1.0/4096)+eps)
 F=cute.make_rmem_tensor((8,),Float32)
 F.fill(0.0)
 for k in cutlass.range_constexpr(8):
  if((pm>>k)&1)!=0:
   sc=_Z(ae,Int32(k))
   for c in cutlass.range_constexpr(2):
    for i in cutlass.range_constexpr(4):
     F[4*c+i]=F[4*c+i]+v[8*k+4*c+i]*(sc*nwv[c][i])
 for c in cutlass.range_constexpr(2):
  _al(out+(Int64(t)*4096+4*tid+2048*c)*2,_v(F[4*c],F[4*c+1]),_v(F[4*c+2],F[4*c+3]))
 if tid==0:
  _aD(mDbg,11)
@cute.kernel
def _zX(mP:cute.Tensor,mLogits:cute.Tensor,mBias:cute.Tensor,mLs:cute.Tensor,mPnw:cute.Tensor,mGid:cute.Tensor,mW13:cute.Tensor,mW2:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mNw:cute.Tensor,mY:cute.Tensor,mTicket:cute.Tensor,mOut:cute.Tensor,mDbg:cute.Tensor,n_tok:Int32,eps:Float32,eps_pn:Float32,RP:cutlass.Constexpr):
 _H()
 F,_,_=cute.arch.thread_idx()
 V,_,_=cute.arch.block_idx()
 N=cute.arch.make_warp_uniform(cute.arch.warp_idx())
 Q=cute.arch.lane_idx()
 if F==0:
  _aD(mDbg,0)
  if const_expr(_s):
   _l6(mDbg,13,Int64(_r5()))
 tc=_ad-1-V
 aC=cutlass.memory.SmemAllocator()
 ag=aC.allocate_array(Uint8,num_elems=_ok,byte_alignment=1024)
 I=ag.toint()
 O=I+_cs+_gs
 if F==0:
  for i in cutlass.range_constexpr(_co):
   _L(I+_cs+8*i,Int32(1))
   _L(I+_cs+8*(_co+i),Int32(_k))
  _L(O,Int32(1))
  _L(O+8,Int32(_k))
  for i in cutlass.range_constexpr(2):
   _L(O+16+8*i,Int32(_k))
   _L(O+32+8*i,Int32(1))
  _L(O+48,Int32(1))
  _L(O+56,Int32(1))
  _L(O+64,Int32(_k))
  cute.arch.mbarrier_init_fence()
 if F<_eC:
  _x(I+_fv+F*4,Int32(0))
  if F==0:
   _aD(mDbg,15)
 if N<n_tok:
  ay=Int32(0)
  if const_expr(_ae):
   ay=_pw(_g(mTicket)+Int64(_gt*4),I+_eV,I+_eW,I+_ct,N,Q,_s)
  if ay==0:
   if const_expr(RP==1):
    _Cm(_g(mTicket)+Int64(_nz*4))
   ap=cute.make_tensor(cute.recast_ptr(ag+_dC,dtype=Float32),cute.make_layout((_w,_k),stride=(1,_w)))
   au=cute.make_tensor(cute.recast_ptr(ag+(_dC+_k*_w*4),dtype=Int32),cute.make_layout((_a,_k),stride=(1,_a)))
   rl=cute.make_layout((_dr,_a),stride=(_a,1))
   _l3(mLogits,mBias,cute.make_tensor(cute.recast_ptr(ag+_eV,dtype=Int32),rl),cute.make_tensor(cute.recast_ptr(ag+_eW,dtype=Float32),rl),cute.make_tensor(cute.recast_ptr(ag+_ct,dtype=Int32),rl),mLs,N,Q,au[None,N],ap[None,N],False,(1,8,8)[RP])
 if(F>=n_tok*_a)&(F<_bB):
  _x(I+_ct+F*4,Int32(-1))
 if N==_k:
  _ax(I+_jW+Q*4,_d7(_g(mGs2)+Int64(Q)*4))
 if N==_k+1:
  _ax(I+_i2+Q*4,_d7(_g(mGs13)+Int64(Q)*4))
 cute.arch.barrier()
 ae=Int32(-1)
 if F<n_tok*_a:
  ae=_B(I+_ct+F*4)
  if V==0:
   _aU(_g(mGid)+Int64(F)*4,_B(I+_eV+F*4))
 cute.arch.sync_warp()
 rk=_AO(ae)
 if(ae>=0)&(ae<_l)&(rk[0]==0):
  _x(I+_fv+(N*32+ae)*4,rk[1])
 cute.arch.barrier()
 if F==0:
  _aD(mDbg,16)
 al=cute.make_rmem_tensor((3,),Int32)
 if N!=_k+1:
  _zW(I,Q,al)
 if N==_k:
  _xR(I,Q,V,al)
  cute.arch.sync_warp()
  if Q==0:
   _J(O+56)
   _aD(mDbg,14)
 elif N<_k:
  _z1(I,F,N,ae,rk[0],al)
  cute.arch.sync_warp()
  if Q==0:
   _J(O+64)
 _h(O+56,Int32(0))
 Z=_B(I+_fu)
 ax=_B(I+_fu+4)
 if(V<n_tok)&(N<_k):
  pz=Int32(0)
  for k in cutlass.range_constexpr(8):
   ah=_B(I+_ct+(8*V+k)*4)
   pz=pz|cutlass.select_((ah>=0)&(ah<_l),Int32(1),Int32(0))
  if pz==0:
   for c in cutlass.range_constexpr(2):
    _al(_g(mOut)+(Int64(V)*4096+4*F+2048*c)*2,Int32(0),Int32(0))
 if N==_k:
  if Q==0:
   _yO(I,_g(mW13),_g(mW2),_g(mP),Z,ax,mDbg,n_tok)
 elif N==_k+1:
  if const_expr(_ae):
   _nb(_g(mTicket)+Int64(_gt*4),I+_eV,I+_eW,I+_ct,n_tok*_a,Q,V,_bB,_ad,_s,RP!=0)
  _z0(I,Q,Z)
 else:
  pw=[_jO(_g(mPnw)+Int64(8*(h*_w+F%_w))*2)for h in range(2)]
  _h(O+64,Int32(0))
  Y=Int32(0)
  for s in cutlass.range(Z,unroll=1):
   sg=I+_cu+s*32
   ro=_B(sg+16)
   for j in cutlass.range(_B(sg+12),unroll=1):
    Y=Y|(Int32(1)<<(_B(I+_eI+(ro+j)*4)>>3))
  if const_expr(_s):
   Y=(Int32(1)<<n_tok)-1
  if const_expr(_s==0):
   _h(O,Int32(0))
  _sh(I+_hZ,I+_l5,pw,F,V*64+F,n_tok,Y,eps_pn,_g1,_s)
  if const_expr(_s==0):
   cute.arch.barrier(barrier_id=1,number_of_threads=_eC)
  if const_expr(_s):
   if V==0:
    an=_g(mDbg)
    if F<_bB:
     _aU(an+Int64(F)*4,_B(I+_eV+F*4))
     _aU(an+Int64(_bB+F)*4,_B(I+_eW+F*4))
     _aU(an+Int64(2*_bB+F)*4,_B(I+_ct+F*4))
    for r in cutlass.range(n_tok,unroll=1):
     v=_A(I+_hZ+r*_g1+F*16)
     for i in cutlass.range_constexpr(4):
      _aU(an+Int64(1024+r*8192+F*16+4*i),v[i])
  _yN(I,N,Q,F,Z,ax,_g(mY),mDbg)
  if const_expr(_s):
   if F==0:
    ak=Int32(0)
    for s2 in cutlass.range(Z,unroll=1):
     ak=ak+_B(I+_cu+s2*32+8)-_B(I+_cu+s2*32+4)
    _l6(mDbg,10,Int64(ak))
  aj=Int32(0)
  if tc<n_tok:
   for k in cutlass.range_constexpr(8):
    ah=_B(I+_ct+(8*tc+k)*4)
    aj=aj|cutlass.select_((ah>=0)&(ah<_l),Int32(1<<k),Int32(0))
  if const_expr(_s!=3):
   _ck(V*8+N,2047)
   cute.arch.barrier(barrier_id=1,number_of_threads=_eC)
   if F==0:
    _aD(mDbg,12)
   if F<_e*_a:
    s=F//_a
    if s<Z:
     sg=I+_cu+s*32
     if(F%_a)<_B(sg+12):
      p=_B(I+_eI+(_B(sg+16)+F%_a)*4)
      _a_(_g(mTicket)+Int64(p>>3)*4,_B(sg+8)-_B(sg+4))
   if F==0:
    _aD(mDbg,6)
   aD=[_gX(_g(mNw)+Int64(4*F+2048*c)*4)for c in range(2)]
   if aj!=0:
    if F==0:
     Y=_bZ(aj)*_w
     if const_expr(_s==2):
      Y=0
     tk=_g(mTicket)+Int64(tc)*4
     while _ez(tk)<Y:
      _bK(Int32(32))
     _aU(tk,Int32(0))
     _aD(mDbg,8)
    cute.arch.barrier(barrier_id=1,number_of_threads=_eC)
    _yM(I+_ss,I+_jW,I+_ct+32*tc,I+_eW+32*tc,F,N,Q,tc,aj,_g(mY),_g(mOut),aD,eps,mDbg)
    if F==0:
     _aD(mDbg,7)
@cute.jit
def _zY(mP:cute.Tensor,mLogits:cute.Tensor,mBias:cute.Tensor,mLs:cute.Tensor,mPnw:cute.Tensor,mGid:cute.Tensor,mW13:cute.Tensor,mW2:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mNw:cute.Tensor,mY:cute.Tensor,mTicket:cute.Tensor,mOut:cute.Tensor,mDbg:cute.Tensor,n_tok:Int32,eps:Float32,eps_pn:Float32,stream,RP:cutlass.Constexpr):
 _zX(mP,mLogits,mBias,mLs,mPnw,mGid,mW13,mW2,mGs13,mGs2,mNw,mY,mTicket,mOut,mDbg,n_tok,eps,eps_pn,RP).launch(use_pdl=True,grid=(_ad,1,1),block=(_qM,1,1),smem=_ok,stream=stream)
def _v1_b1__compile_all(rp=0):
 fake=cute.runtime.make_fake_tensor
 n=cute.sym_int
 F=lambda dt,align=4:fake(dt,(n(),),stride=(1,),assumed_align=align)
 I=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
 return{"main":cute.compile(_zY,F(BFloat16,16),F(Float32,16),F(Float32),F(Int32),F(BFloat16,16),F(Int32),F(Uint8,16),F(Uint8,16),F(Float32),F(Float32),F(Float32,16),F(Float32,16),F(Int32),F(BFloat16,16),F(Int64,8),Int32(1),Float32(_ai),Float32(_at),I,rp,options="--enable-tvm-ffi")}
def _u7(state:dict)->dict:
 F=state["ab"]["w13"].device
 return{"y":torch.zeros(_bB*_o,dtype=torch.float32,device=F),"ticket":_og(_dr,_gt,_bB,_s,F),"dbg":torch.zeros(_ad*_pH,dtype=torch.int64,device=F),"fns":_v1_b1__compile_all(),}
def _xS(data:_e9,state:dict)->torch.Tensor:
 raise RuntimeError("v1_b1 routes and norms itself: the layer calls _v1_b1_front_call")
def _v1_b1_front_call(p:torch.Tensor,logits:torch.Tensor,bias:torch.Tensor,ls:torch.Tensor,pnw:torch.Tensor,experts:torch.Tensor,state:dict,fn=None,ticket=None)->torch.Tensor:
 O,N,F=state["ab"],state["mx"],state["v1"]["b1"]
 I=torch.empty_like(p)
 (fn or F["fns"]["main"])(p.reshape(-1),logits.reshape(-1),bias,ls,pnw,experts.reshape(-1),O["w13"],O["w2"],N["gs13"],N["gs2"],N["norm_w"],F["y"],F["ticket"]if ticket is None else ticket,I.reshape(-1),F["dbg"],p.shape[0],_ai,_at)
 return I
_fl=_o//BK
_df=BK*2+16
_eM=2*4096//16
_eh=_o//16
_Ap,_CX,_zq,_r2=0,8,16,32
_pa=_w*_k
_eL=192
_ox=_eL//32
_jE=(_ox+4)//5
_gl=32+_eL//16
_kO=_ox*32
_jo=_kO+_eL
_iw=_jo+_gl
_iv=_iw+_gl
_kN=_iv+_gl
_mI=_kN+32
_mH=_mI+4
_iH=100
@dsl_user_op
def _oz(addr:Int64,*,loc=None,ip=None):
 _r(None,[_i(addr,Int64)],"prefetch.global.L2::evict_last [$0];","l",side_effects=True)
@dsl_user_op
def _pb(v:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*2),[_i(v,Int32)],"{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $2, 0xffffffff;\n\tmov.u32 l, %lanemask_lt;\n\t""and.b32 l, l, m;\n\tpopc.b32 $0, l;\n\tpopc.b32 $1, m;\n\t}","=r,=r,r",side_effects=True)
 return _au(F,Int32,2)
@dsl_user_op
def _jF(*,loc=None,ip=None):
 _r(None,[],"barrier.cluster.arrive.release;","",side_effects=True)
@dsl_user_op
def _kP(*,loc=None,ip=None):
 _r(None,[],"barrier.cluster.wait.acquire;","",side_effects=True)
@dsl_user_op
def _dw(dst:Int32,src:Int64,size:Int32,*,loc=None,ip=None):
 _r(None,[_i(dst,Int32),_i(src,Int64),_i(size,Int32)],"{\n\t.reg .b64 pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 0f3F800000;\n\t""cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2, pol;\n\t}","r,l,r",side_effects=True)
@dsl_user_op
def _r3(q:Int32,s:Int32,mul:Int32,high:cutlass.Constexpr,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*4),[_i(q,Int32),_i(s,Int32),_i(mul,Int32)],_da("0x4342"if high else"0x4140"),"=r,=r,=r,=r,r,r,r")
 return _au(F,Int32,4)
@dsl_user_op
def _Aq(gt:Float32,up:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(gt,Float32),_i(up,Float32)],"{\n\t.reg .f32 e, d;\n\t""mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t""add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t""mul.ftz.f32 $0, $0, $2;\n\t}","=f,f,f"))
@cute.jit
def _ye(acc:cute.Tensor,wv:cute.Tensor,sv:cute.Tensor,woff:cutlass.Constexpr,xs:Int32,lane:Int32,mul:Int32,x1_addr:Int32,x1_row0:Int32,MB:cutlass.Constexpr,NTA:cutlass.Constexpr,X1:cutlass.Constexpr):
 for O in cutlass.range_constexpr(2):
  a=[]
  for h in cutlass.range_constexpr(2):
   a.append([_r3(wv[woff+I*4+O*2+h],sv[woff//2+I*2+O],mul,h==1)for I in range(MB)])
  for N in cutlass.range_constexpr(0,NTA,2):
   b=[]
   for u in cutlass.range_constexpr(2):
    if const_expr(N+u<NTA):
     b.append(_m8(xs+((N+u)*8+(lane&7))*_df+(O*32+(lane>>3)*8)*2))
   for h in cutlass.range_constexpr(2):
    for u in cutlass.range_constexpr(2):
     if const_expr(N+u<NTA):
      for I in cutlass.range_constexpr(MB):
       F=(I*NTA+N+u)*4
       d=_rg(a[h][I],b[u][2*h],b[u][2*h+1],[acc[F],acc[F+1],acc[F+2],acc[F+3]])
       for r in cutlass.range_constexpr(4):
        acc[F+r]=d[r]
@cute.jit
def _rv(acc:cute.Tensor,red:Int32,kw:Int32,rw:Int32,lane:Int32,nthreads:Int32,use_named:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,ACC:cutlass.Constexpr):
 if kw>0:
  I=red+(((kw-1)*RW+rw)*ACC*32+lane*4)*4
  for i in cutlass.range_constexpr(0,ACC,4):
   _yy(I+i*128,acc[i],acc[i+1],acc[i+2],acc[i+3])
 _M(Int32(1),nthreads)
 if kw==0:
  for k in cutlass.range_constexpr(1,KW):
   N=red+(((k-1)*RW+rw)*ACC*32+lane*4)*4
   for i in cutlass.range_constexpr(0,ACC,4):
    Q=_bz(N+i*128)
    for r in cutlass.range_constexpr(4):
     acc[i+r]=acc[i+r]+Q[r]
@cute.jit
def _rt(acc:cute.Tensor,gscale:Float32,out:Int64,yz:Int64,zero:Int32,e:Int32,unit:Int32,r0:Int32,nrows:Int32,lane:Int32,MB:cutlass.Constexpr,NTA:cutlass.Constexpr,U:cutlass.Constexpr,GATED:cutlass.Constexpr,RED:cutlass.Constexpr):
 g=lane>>2
 V=lane&3
 gs=gscale
 if const_expr(GATED):
  F=U*8
  Y=out+(Int64(r0+V*2)*F+unit*8+g)*2
  for Q in cutlass.range_constexpr(MB):
   for N in cutlass.range_constexpr(NTA):
    for c in cutlass.range_constexpr(2):
     O=(Q*NTA+N)*4
     o=_Aq(acc[O+c]*gs,acc[O+2+c]*gs)
     _yx(Y,o,V*2+(N*8+c),nrows,((N*8+c)*F+Q*8)*2)
  if zero!=0:
   zb=yz+(Int64(r0+(lane>>3))*_o+unit*8+(lane&7)*4)*4
   for i in cutlass.range_constexpr(4):
    _Bn(zb,(lane>>3)+i*4,nrows,i*4*_o*4)
 else:
  I=U*16
  Y=out+(Int64(r0+V*2)*I+unit*16+g)*4
  for Q in cutlass.range_constexpr(MB):
   for N in cutlass.range_constexpr(NTA):
    for j in cutlass.range_constexpr(4):
     v=acc[(Q*NTA+N)*4+j]*gs
     Z=((N*8+(j&1))*I+Q*16+(j>>1)*8)*4
     if const_expr(RED):
      _zK(Y,v,V*2+(N*8+(j&1)),nrows,Z)
     else:
      _zL(Y,v,V*2+(N*8+(j&1)),nrows,Z)
@cute.jit
def _qj(done1:Int64,item:Int32,tiles1:Int32):
 while _oe(done1+Int64(item)*4)<tiles1:
  _bK(Int32(64))
def _fI(RW,KW,MB,NT):
 w=KW*RW*MB*_aM
 s=KW*RW*MB*BK
 x=KW*NT*8*_df
 return w,s,(w+s+x+127)//128*128
def _iI(RW,KW,MB,NT,PX):
 _,_,F=_fI(RW,KW,MB,NT)
 return PX*F+2*PX*8+((KW-1)*RW*MB*NT*4*32*4)
@cute.jit
def _yf(wq:Int64,ws:Int64,x:Int64,route_token:Int32,stages:Int32,full:Int32,empty:Int32,hdr:Int32,state:cute.Tensor,e:Int32,tile:Int32,r0:Int32,nrows:Int32,kb0:Int32,nkb:Int32,wk:Int32,lane:Int32,PRE:cutlass.Constexpr,done1:Int64,item:Int32,tiles1:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,DYN:cutlass.Constexpr,EF:cutlass.Constexpr):
 W,S,ae=_fI(RW,KW,MB,NT)
 al=_fl//KW
 aF=RW*MB*_aM//16
 aE=RW*MB*BK//16
 ap=NT*8*8
 XJ=(ap+31)//32
 aA=Int64(e)*(_fl*U)+tile*(RW*MB)
 Z=cute.make_rmem_tensor((XJ,),Int64)
 N=cute.make_rmem_tensor((XJ,),Int32)
 for j in cutlass.range_constexpr(XJ):
  Z[j]=x
  N[j]=Int32(0)
 i0=0
 if const_expr(PRE):
  ak=cutlass.min(nkb,Int32(PX))
  s0=state[0]
  ay=Int32(0)
  nx=Int32(0)
  for j in cutlass.range_constexpr(XJ):
   V=lane+j*32
   aw=V>>3
   ah=(V<ap)&(aw<nrows)
   Y=Int32(0)
   if ah:
    Y=r0+aw
   Z[j]=x+(Int64(Y)*_o+(V&7)*8)*2
   N[j]=cutlass.select_(ah,Int32(16),Int32(0))
  for pi in cutlass.range(ak,unroll=1):
   F=state[0]
   _h(empty+F*8,state[1])
   aH=stages+F*ae
   if lane==0:
    if pi==0:
     _x(hdr+F*4,wk)
    _J(full+F*8)
   for O in cutlass.range_constexpr(KW):
    aq=aA+Int64(O*al+kb0+pi)*U
    aC=aH+O*(RW*MB*_aM)
    aB=aH+W+O*(RW*MB*BK)
    for V in cutlass.range_constexpr(0,aF,32):
     _dw(aC+(V+lane)*16,wq+aq*_aM+(V+lane)*16,Int32(16))
    for V in cutlass.range_constexpr(0,aE,32):
     _dw(aB+(V+lane)*16,ws+aq*BK+(V+lane)*16,Int32(16))
   if F+1==PX:
    state[0]=Int32(0)
    state[1]=state[1]^1
   else:
    state[0]=F+1
   if ay==0:
    v=Int32(0)
    if lane==0:
     v=_oe(done1+Int64(item)*4)
     if pi==ak-1:
      while v<tiles1:
       _bK(Int32(64))
       v=_oe(done1+Int64(item)*4)
    ay=_K(cutlass.select_(v>=tiles1,Int32(1),Int32(0)),Int32(0))
    _hI()
   if ay!=0:
    for q in cutlass.range(nx,pi+1,unroll=1):
     qs=s0+q
     if qs>=PX:
      qs=qs-PX
     for O in cutlass.range_constexpr(KW):
      aD=stages+qs*ae+W+S+O*(NT*8*_df)
      for j in cutlass.range_constexpr(XJ):
       V=lane+j*32
       _aZ(aD+(V>>3)*_df+(V&7)*16,Z[j]+Int64(O*al+kb0+q)*(BK*2),N[j])
     _Y(full+qs*8)
    nx=pi+1
  i0=ak
 for i in cutlass.range(i0,nkb,unroll=1):
  I=state[0]
  _h(empty+I*8,state[1])
  st=stages+I*ae
  fb=full+I*8
  if lane==0:
   if i==0:
    _x(hdr+I*4,wk)
   _J(fb)
  for O in cutlass.range_constexpr(KW):
   kb=O*al+kb0+i
   aG=aA+Int64(kb)*U
   aN=wq+aG*_aM
   aK=ws+aG*BK
   aM=st+O*(RW*MB*_aM)
   aJ=st+W+O*(RW*MB*BK)
   for c in cutlass.range_constexpr(0,aF,32):
    _dw(aM+(c+lane)*16,aN+(c+lane)*16,Int32(16))
   for c in cutlass.range_constexpr(0,aE,32):
    _dw(aJ+(c+lane)*16,aK+(c+lane)*16,Int32(16))
  if i==0:
   for j in cutlass.range_constexpr(XJ):
    c=lane+j*32
    az=c>>3
    am=(c<ap)&(az<nrows)
    Q=Int32(0)
    if am:
     if const_expr(GATED):
      Q=_n(route_token+(r0+az)*4)
     else:
      Q=r0+az
    Z[j]=x+(Int64(Q)*_o+(c&7)*8)*2
    N[j]=cutlass.select_(am,Int32(16),Int32(0))
  for O in cutlass.range_constexpr(KW):
   kb=O*al+kb0+i
   aO=st+W+S+O*(NT*8*_df)
   for j in cutlass.range_constexpr(XJ):
    c=lane+j*32
    _aZ(aO+(c>>3)*_df+(c&7)*16,Z[j]+Int64(kb)*(BK*2),N[j])
  _Y(full+I*8)
  if I+1==PX:
   state[0]=Int32(0)
   state[1]=state[1]^1
  else:
   state[0]=I+1
@cute.jit
def _ru(acc:cute.Tensor,part:Int64,ticket:Int64,w:Int32,ks:Int32,lane:Int32,KS:cutlass.Constexpr,ACC:cutlass.Constexpr,ACC_MAX:cutlass.Constexpr)->Int32:
 F=part+Int64(w)*(KS*ACC_MAX*128)+Int64(lane)*4
 for i in cutlass.range_constexpr(ACC):
  _bw(F+Int64(ks*ACC+i)*128,acc[i])
 _ug()
 _hI()
 t=Int32(0)
 if lane==0:
  t=_bF(ticket+Int64(w)*4,Int32(1))
 t=_K(t,Int32(0))
 I=Int32(0)
 if t==KS-1:
  _ug()
  for i in cutlass.range_constexpr(ACC):
   acc[i]=_aB(F+Int64(i)*128)
  for k in cutlass.range_constexpr(1,KS):
   for i in cutlass.range_constexpr(ACC):
    acc[i]=acc[i]+_aB(F+Int64(k*ACC+i)*128)
  if lane==0:
   _aU(ticket+Int64(w)*4,Int32(0))
  I=Int32(1)
 return I
@cute.jit
def _pc(gscale:Int64,out:Int64,yz:Int64,zero:Int32,done1:Int64,part:Int64,ticket:Int64,stages:Int32,full:Int32,empty:Int32,red:Int32,state:cute.Tensor,tile:Int32,e:Int32,item:Int32,r0:Int32,nrows:Int32,nkb:Int32,ks:Int32,slot:Int32,mul:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,NTA:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,WDONE:cutlass.Constexpr):
 W,S,ag=_fI(RW,KW,MB,NT)
 aA=_fl//KW
 Q=MB*NTA*4
 CW=RW*KW
 Z,_,_=cute.arch.thread_idx()
 ae=Z//32
 I=Z%32
 g=I>>2
 Y=ae%RW
 V=ae//RW
 al=tile*(RW*MB)+Y*MB
 am=V*(RW*MB*_aM)+Y*(MB*_aM)+I*16
 aj=W+V*(RW*MB*BK)+Y*(MB*BK)+g*8
 an=W+S+V*(NT*8*_df)
 O=cute.make_rmem_tensor((Q,),Float32)
 for i in cutlass.range_constexpr(Q):
  O[i]=Float32(0.0)
 wv=cute.make_rmem_tensor((MB*4,),Int32)
 sv=cute.make_rmem_tensor((MB*2,),Int32)
 aq=_d7(gscale+Int64(e)*4)
 for i in cutlass.range(nkb,unroll=1):
  N=state[0]
  _h(full+N*8,state[1])
  st=stages+N*ag
  for mb in cutlass.range_constexpr(MB):
   w4=_c4(st+am+mb*_aM)
   s2=_ey(st+aj+mb*BK)
   for r in cutlass.range_constexpr(4):
    wv[mb*4+r]=w4[r]
   for r in cutlass.range_constexpr(2):
    sv[mb*2+r]=s2[r]
  _ye(O,wv,sv,0,st+an,I,mul,Int32(0),Int32(0),MB,NTA,False)
  _hI()
  if I==0:
   _J(empty+N*8)
  if N+1==PX:
   state[0]=Int32(0)
   state[1]=state[1]^1
  else:
   state[0]=N+1
 _rv(O,red,V,Y,I,Int32(CW*32),True,RW,KW,Q)
 if V==0:
  F=Int32(1)
  if const_expr(KS>1 and GATED):
   if slot>=0:
    F=_ru(O,part,ticket,slot*RW+Y,ks,I,KS,Q,MB*NT*4)
  if F!=0:
   _rt(O,aq,out,yz,zero,e,al,r0,nrows,I,MB,NTA,U,GATED,KS>1 and not GATED)
 _M(Int32(1),Int32(CW*32))
 if const_expr(GATED and not WDONE):
  if Z==0:
   _a_(done1+Int64(item)*4,Int32(1))
@cute.jit
def _r4(wk:Int32,tiles:Int32,n_early:Int32,out:cute.Tensor,KW:cutlass.Constexpr,KS:cutlass.Constexpr):
 out[2]=Int32(0)
 out[3]=Int32(_fl//KW)
 out[4]=Int32(-1)
 w=wk
 if const_expr(KS>1):
  if wk>=n_early:
   F=(wk-n_early)//KS
   out[2]=wk-n_early-F*KS
   out[3]=Int32(_fl//(KW*KS))
   out[4]=F
   w=n_early+F
 out[0]=w//tiles
 out[1]=w-out[0]*tiles
@dsl_user_op
def _yy(addr:Int32,a:Float32,b:Float32,c:Float32,d:Float32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32),_i(a,Float32),_i(b,Float32),_i(c,Float32),_i(d,Float32)],"st.shared.v4.f32 [$0], {$1, $2, $3, $4};","r,f,f,f,f",side_effects=True)
@dsl_user_op
def _bz(addr:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*4),[_i(addr,Int32)],"ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];","=f,=f,=f,=f,r",side_effects=True)
 return _au(F,Float32,4)
@dsl_user_op
def _zK(base:Int64,v:Float32,n:Int32,nrows:Int32,off:cutlass.Constexpr,*,loc=None,ip=None):
 _r(None,[_i(base,Int64),_i(v,Float32),_i(n,Int32),_i(nrows,Int32)],"{\n\t.reg .pred q;\n\tsetp.lt.s32 q, $2, $3;\n\t@q red.global.add.f32 [$0+"+str(off)+"], $1;\n\t}","l,f,r,r",side_effects=True)
@dsl_user_op
def _zL(base:Int64,v:Float32,n:Int32,nrows:Int32,off:cutlass.Constexpr,*,loc=None,ip=None):
 _r(None,[_i(base,Int64),_i(v,Float32),_i(n,Int32),_i(nrows,Int32)],"{\n\t.reg .pred q;\n\tsetp.lt.s32 q, $2, $3;\n\t@q st.global.f32 [$0+"+str(off)+"], $1;\n\t}","l,f,r,r",side_effects=True)
@dsl_user_op
def _yx(base:Int64,v:Float32,n:Int32,nrows:Int32,off:cutlass.Constexpr,*,loc=None,ip=None):
 _r(None,[_i(base,Int64),_i(v,Float32),_i(n,Int32),_i(nrows,Int32)],"{\n\t.reg .pred q;\n\t.reg .b16 h;\n\tsetp.lt.s32 q, $2, $3;\n\tcvt.rn.bf16.f32 h, $1;\n\t""@q st.global.b16 [$0+"+str(off)+"], h;\n\t}","l,f,r,r",side_effects=True)
@dsl_user_op
def _Bn(base:Int64,n:Int32,nrows:Int32,off:cutlass.Constexpr,*,loc=None,ip=None):
 _r(None,[_i(base,Int64),_i(n,Int32),_i(nrows,Int32)],"{\n\t.reg .pred q;\n\t.reg .b32 z;\n\tmov.b32 z, 0;\n\tsetp.lt.s32 q, $1, $2;\n\t""@q st.global.v4.b32 [$0+"+str(off)+"], {z, z, z, z};\n\t}","l,r,r",side_effects=True)
@cute.jit
def _nC(mWq:cute.Tensor,mWs:cute.Tensor,mX:cute.Tensor,rt:Int32,mDone1:cute.Tensor,stages:Int32,full:Int32,empty:Int32,hdr:Int32,state:cute.Tensor,wu:cute.Tensor,wk:Int32,tiles:Int32,n_early:Int32,max_items:Int32,tiles1:Int32,lane:Int32,GF:cutlass.Constexpr,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,DYN:cutlass.Constexpr,tag:Int32,EF:cutlass.Constexpr,pre:cute.Tensor,use_pre:Int32):
 _r4(wk,tiles,n_early,wu,KW,KS)
 F=wu[0]
 e=_n(rt+(_jo+F)*4)
 N=_n(rt+(_iw+F)*4)
 I=_n(rt+(_iv+F)*4)
 if const_expr(not GATED and(GF&2)==0):
  if lane==0:
   _qj(_g(mDone1),F,tiles1)
  _hI()
 _yf(_g(mWq),_g(mWs),_g(mX),rt+_kO*4,stages,full,empty,hdr,state,e,wu[1],N,I,wu[2]*wu[3],wu[3],tag,lane,(not GATED)and(GF&2)!=0,_g(mDone1),F,tiles1,U,RW,KW,MB,NT,PX,GATED,DYN,EF)
@cute.jit
def _gz(mGs:cute.Tensor,mOut:cute.Tensor,mYz:cute.Tensor,zero_from:Int32,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,rt:Int32,stages:Int32,full:Int32,empty:Int32,red:Int32,state:cute.Tensor,wu:cute.Tensor,wk:Int32,tiles:Int32,n_early:Int32,max_items:Int32,mul:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,DYN:cutlass.Constexpr,WDONE:cutlass.Constexpr):
 _r4(wk,tiles,n_early,wu,KW,KS)
 F=wu[0]
 Q=wu[1]
 e=_n(rt+(_jo+F)*4)
 Y=_n(rt+(_iw+F)*4)
 I=_n(rt+(_iv+F)*4)
 O=_g(mTicket)+8
 V=cutlass.select_(F>=zero_from,Int32(1),Int32(0))
 N=(_g(mGs),_g(mOut),_g(mYz),V,_g(mDone1),_g(mPart),O,stages,full,empty,red,state,Q,e,F,Y,I,wu[3],wu[2],wu[4],mul)
 if I<=8:
  _pc(*N,U,RW,KW,MB,NT,1,PX,GATED,KS,WDONE)
 else:
  _pc(*N,U,RW,KW,MB,NT,2,PX,GATED,KS,WDONE)
@cute.kernel
def _t3(mW13q:cute.Tensor,mW13s:cute.Tensor,mGs13:cute.Tensor,mX:cute.Tensor,mIds:cute.Tensor,mInter:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,mPart1:cute.Tensor,mTicket1:cute.Tensor,max_items:Int32,mul:Int32,late_cap:Int32,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,KS:cutlass.Constexpr,NOWAIT:cutlass.Constexpr,KS1:cutlass.Constexpr,GF:cutlass.Constexpr):
 _H()
 _,_,aL=_fI(RW,KW,MB,NT)
 CW=RW*KW
 aS,_,_=cute.arch.thread_idx()
 aX,_,_=cute.arch.grid_dim()
 ay=cute.arch.make_warp_uniform(aS//32)
 I=aS%32
 a7=cutlass.memory.SmemAllocator()
 Q=a7.allocate_array(cutlass.Uint8,num_elems=_iI(RW,KW,MB,NT,PX)+BK,byte_alignment=128).toint()
 rt=a7.allocate_array(Int32,num_elems=_mH,byte_alignment=16).toint()
 Z=Q+PX*aL
 Y=Z+PX*8
 aO=Q+PX*aL+2*PX*8
 aN=Q+_iI(RW,KW,MB,NT,PX)
 aM=_g(mTicket)
 aW,_,_=cute.arch.block_idx()
 if aS==0:
  for s in cutlass.range_constexpr(PX):
   _L(Z+s*8,Int32(33))
   _L(Y+s*8,Int32(CW))
  cute.arch.mbarrier_init_fence()
 if ay==0:
  xl=aW*32+I
  if xl<(mX.shape[0]>>6):
   _oz(_g(mX)+Int64(xl)*128)
 cute.arch.griddepcontrol_wait()
 aR=mIds.shape[0]
 aB=(aR+31)>>5
 for i in cutlass.range(aS,_ox*32,(CW+1)*32,unroll=1):
  _x(rt+i*4,Int32(0))
 am=cute.make_rmem_tensor((_jE,),Int32)
 aK=cute.make_rmem_tensor((_jE,),Int32)
 for k in cutlass.range_constexpr(_jE):
  a5=(ay+k*(CW+1))*32+I
  ax=Int32(-1)
  if a5<aR:
   ax=_ge(_g(mIds)+Int64(a5)*4)
  am[k]=cutlass.select_((ax>=0)&(ax<32),ax,Int32(-1))
 cute.arch.barrier()
 for k in cutlass.range_constexpr(_jE):
  au=ay+k*(CW+1)
  aK[k]=Int32(0)
  if au<aB:
   aF,aZ=_pb(cutlass.select_(am[k]>=0,am[k],64+I))
   aK[k]=aF
   if(aF==0)&(am[k]>=0):
    _x(rt+(au*32+am[k])*4,aZ)
 cute.arch.barrier()
 if ay==0:
  ah=Int32(0)
  for c in cutlass.range(aB,unroll=1):
   aq=rt+(c*32+I)*4
   ax=_n(aq)
   _x(aq,ah)
   ah=ah+ax
  az=ah
  for o in cutlass.range_constexpr(5):
   aq=_d8(az,Int32(1<<o))
   if I>=(1<<o):
    az=az+aq
  aG=az-ah
  _x(rt+(_kN+I)*4,aG)
  ag=ah*32+(31-I)
  for lk in cutlass.range_constexpr(1,6):
   for lj in cutlass.range_constexpr(lk-1,-1,-1):
    a4=_b8(ag,Int32(1<<lj))
    a9=((I>>lj)&1)==((I>>lk)&1)
    ag=cutlass.select_(a9,cutlass.max(ag,a4),cutlass.min(ag,a4))
  aP=ag>>5
  aQ=31-(ag&31)
  aI=(aP+_k-1)//_k
  ap=aI
  for o in cutlass.range_constexpr(5):
   aq=_d8(ap,Int32(1<<o))
   if I>=(1<<o):
    ap=ap+aq
  aw=ap-aI
  a8=_K(aG,aQ)
  for k in cutlass.range(aI,unroll=1):
   _x(rt+(_jo+aw+k)*4,aQ)
   _x(rt+(_iw+aw+k)*4,a8+k*_k)
   _x(rt+(_iv+aw+k)*4,cutlass.min(Int32(_k),aP-k*_k))
  if I==31:
   _x(rt+_mI*4,ap)
 cute.arch.barrier()
 for k in cutlass.range_constexpr(_jE):
  au=ay+k*(CW+1)
  if(au<aB)&(am[k]>=0):
   a6=_n(rt+(_kN+am[k])*4)+_n(rt+(au*32+am[k])*4)+aK[k]
   _x(rt+(_kO+a6)*4,(au*32+I)>>3)
 cute.arch.barrier()
 cute.arch.griddepcontrol_launch_dependents()
 aj=_eM//(RW*MB)
 N=_eh//(RW*MB)
 aJ=cute.make_rmem_tensor((3,),Int32)
 aJ[0]=Int32(0)
 aJ[1]=Int32(0)
 aJ[2]=Int32(0)
 V=_n(rt+_mI*4)
 n1=V*aj
 ae=n1
 aD=aj*1
 n1=ae+(n1-ae)*KS1
 O=V
 n2=V*N
 O=V-late_cap
 if O<0:
  O=Int32(0)
 n2=O*N+(V-O)*N*KS
 aA=n1+n2
 wu=cute.make_rmem_tensor((5,),Int32)
 F=cute.make_rmem_tensor((2,),Int32)
 F[0]=Int32(0)
 if ay==CW:
  F[1]=Int32(1)
  go=Int32(1)
  aH=Int32(1)
  while go!=0:
   wk=aW
   if aH==0:
    if I==0:
     wk=aX+_bF(aM,Int32(1))
    wk=_K(wk,Int32(0))
   aU=aH
   aH=Int32(0)
   if wk<n1:
    _nC(mW13q,mW13s,mX,rt,mDone1,Q,Z,Y,aN,F,wu,wk,aj,ae,max_items,aj,I,GF,_eM,RW,KW,MB,NT,PX,True,KS1,True,wk,True,aJ,aU)
   elif wk<aA:
    _nC(mW2q,mW2s,mInter,rt,mDone1,Q,Z,Y,aN,F,wu,wk-n1,N,O*N,max_items,aD,I,GF,_eh,RW,KW,MB,NT,PX,False,KS,True,wk,True,aJ,Int32(0))
   else:
    an=F[0]
    _h(Y+an*8,F[1])
    if I==0:
     _x(aN+an*4,aA)
     _qE(Z+an*8,Int32(33))
     if _bF(aM+4,Int32(1))==aX-1:
      _aU(aM,Int32(0))
      _aU(aM+4,Int32(0))
    go=Int32(0)
  _by(0)
 else:
  F[1]=Int32(0)
  go=Int32(1)
  while go!=0:
   an=F[0]
   _h(Z+an*8,F[1])
   wk=_n(aN+an*4)
   if wk<ae:
    _gz(mGs13,mInter,mY,O,mDone1,mPart1,mTicket1,rt,Q,Z,Y,aO,F,wu,wk,aj,ae,max_items,mul,_eM,RW,KW,MB,NT,PX,True,1,True,KS1>1)
   elif wk<n1:
    _gz(mGs13,mInter,mY,O,mDone1,mPart1,mTicket1,rt,Q,Z,Y,aO,F,wu,wk,aj,ae,max_items,mul,_eM,RW,KW,MB,NT,PX,True,KS1,True,KS1>1)
   elif wk<n1+O*N:
    _gz(mGs2,mY,mY,V,mDone1,mPart,mTicket,rt,Q,Z,Y,aO,F,wu,wk-n1,N,O*N,max_items,mul,_eh,RW,KW,MB,NT,PX,False,1,True,False)
   elif wk<aA:
    _gz(mGs2,mY,mY,V,mDone1,mPart,mTicket,rt,Q,Z,Y,aO,F,wu,wk-n1,N,O*N,max_items,mul,_eh,RW,KW,MB,NT,PX,False,KS,True,False)
   else:
    go=Int32(0)
@cute.jit
def _wu(mW13q:cute.Tensor,mW13s:cute.Tensor,mGs13:cute.Tensor,mX:cute.Tensor,mIds:cute.Tensor,mInter:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,mPart1:cute.Tensor,mTicket1:cute.Tensor,max_items:Int32,mul:Int32,late_cap:Int32,grid:Int32,stream,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,MINB:cutlass.Constexpr,KS:cutlass.Constexpr,NOWAIT:cutlass.Constexpr,KS1:cutlass.Constexpr,GF:cutlass.Constexpr=0):
 F=_iI(RW,KW,MB,NT,PX)+BK+128+_mH*4+16
 _t3(mW13q,mW13s,mGs13,mX,mIds,mInter,mW2q,mW2s,mGs2,mY,mDone1,mPart,mTicket,mPart1,mTicket1,max_items,mul,late_cap,RW,KW,MB,NT,PX,KS,NOWAIT,KS1,GF).launch(grid=(grid,1,1),block=((RW*KW+1)*32,1,1),smem=F,stream=stream,use_pdl=True,min_blocks_per_mp=MINB,preferred_smem_carveout=_iH)
@dsl_user_op
def _rC(la:Int32,bar:Int32,rank:Int32,v:Float32,*,loc=None,ip=None):
 _r(None,[_i(la,Int32),_i(bar,Int32),_i(rank,Int32),_i(v,Float32)],"{\n\t.reg .b32 a, b;\n\tmapa.shared::cluster.u32 a, $0, $2;\n\tmapa.shared::cluster.u32 b, $1, $2;\n\t""st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [a], $3, [b];\n\t}","r,r,r,f",side_effects=True)
@dsl_user_op
def _nI(bar:Int32,parity:Int32,*,loc=None,ip=None):
 _r(None,[_i(bar,Int32),_i(parity,Int32)],"{\n\t.reg .pred q;\n\tLCW:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$0], $1;\n\t""@!q bra LCW;\n\t}","r,r",side_effects=True)
@cute.kernel
def _uP(mY:cute.Tensor,mTopkW:cute.Tensor,mNormW:cute.Tensor,mOut:cute.Tensor,mIds:cute.Tensor,mDone1:cute.Tensor,max_items:Int32,eps:Float32):
 _H()
 cute.arch.griddepcontrol_launch_dependents()
 F,_,_=cute.arch.thread_idx()
 bx,by,_=cute.arch.block_idx()
 gx,gy,_=cute.arch.grid_dim()
 aA=F//32
 ax=F%32
 t=bx
 am=(by*256+F)*4
 Q=cutlass.memory.SmemAllocator()
 N=Q.allocate_array(Int32,num_elems=32,byte_alignment=16).toint()
 Y=Q.allocate_array(Int32,num_elems=_a,byte_alignment=16).toint()
 aj=Q.allocate_array(Float32,num_elems=8*_a,byte_alignment=16).toint()
 ae=Q.allocate_array(Float32,num_elems=4*_a,byte_alignment=16).toint()
 Z=Q.allocate_array(Int64,num_elems=1,byte_alignment=8).toint()
 aq=Q.allocate_array(Float32,num_elems=_a,byte_alignment=16).toint()
 ak=gx*_a
 w=_gX(_g(mNormW)+Int64(am)*4)
 es=cute.make_rmem_tensor((_a,),Int32)
 ag=cute.make_rmem_tensor((_a,),Float32)
 for s in cutlass.range_constexpr(_a):
  es[s]=_ge(_g(mIds)+Int64(t*_a+s)*4)
  ag[s]=_d7(_g(mTopkW)+Int64(t*_a+s)*4)
 if F==0:
  _L(Z,Int32(1))
  _pv(Z,Int32(12*_a))
  cute.arch.mbarrier_init_fence()
 if F<32:
  _x(N+F*4,Int32(0))
 if F<_a:
  _x(Y+F*4,Int32(0))
 cute.arch.barrier()
 for k in cutlass.range_constexpr((_eL+255)//256):
  pp=F+k*256
  if pp<ak:
   v=_ge(_g(mIds)+Int64(pp)*4)
   if(v>=0)&(v<32):
    _hf(N+v*4,Int32(1))
    for s in cutlass.range_constexpr(_a):
     if(v==es[s])&(pp<t*_a+s):
      _hf(Y+s*4,Int32(1))
 cute.arch.barrier()
 if F<32:
  c=_n(N+F*4)
  rc=c
  for o in cutlass.range_constexpr(5):
   a=_d8(rc,Int32(1<<o))
   if F>=(1<<o):
    rc=rc+a
  _x(N+F*4,rc-c)
 cute.arch.barrier()
 I=cute.make_rmem_tensor((_a,),Int32)
 for s in cutlass.range_constexpr(_a):
  I[s]=Int32(-1)
  if(es[s]>=0)&(es[s]<32):
   I[s]=_n(N+es[s]*4)+_n(Y+s*4)
 _jF()
 _kP()
 cute.arch.griddepcontrol_wait()
 yv=cute.make_rmem_tensor((_a*4,),Float32)
 for s in cutlass.range_constexpr(_a):
  for i in cutlass.range_constexpr(4):
   yv[s*4+i]=Float32(0.0)
  if I[s]>=0:
   v4=_gX(_g(mY)+(Int64(I[s])*_o+am)*4)
   for i in cutlass.range_constexpr(4):
    yv[s*4+i]=v4[i]
 for s in cutlass.range_constexpr(_a):
  q=Float32(0.0)
  for i in cutlass.range_constexpr(4):
   u=yv[s*4+i]*w[i]
   q=q+u*u
  for o in cutlass.range_constexpr(5):
   q=q+_f(q,Int32(16>>o))
  if ax==0:
   _ax(aj+(aA*_a+s)*4,q)
 cute.arch.barrier()
 if F<_a:
  q=Float32(0.0)
  for k in cutlass.range_constexpr(8):
   q=q+_aa(aj+(k*_a+F)*4)
  for r in cutlass.range_constexpr(1,4):
   _rC(ae+(by*_a+F)*4,Z,(by+r)&3,q)
  _nI(Z,Int32(0))
  t4=Float32(0.0)
  for r in cutlass.range_constexpr(4):
   t4=t4+cutlass.select_(by==r,q,_aa(ae+(r*_a+F)*4))
  _ax(aq+F*4,t4)
 cute.arch.barrier()
 V=cute.make_rmem_tensor((4,),Float32)
 for i in cutlass.range_constexpr(4):
  V[i]=Float32(0.0)
 for s in cutlass.range_constexpr(_a):
  if I[s]>=0:
   sc=ag[s]*_bf(_aa(aq+s*4)*(1.0/_o)+eps)
   for i in cutlass.range_constexpr(4):
    V[i]=V[i]+yv[s*4+i]*w[i]*sc
 _al(_g(mOut)+(Int64(t)*_o+am)*2,_v(V[0],V[1]),_v(V[2],V[3]))
 if(bx==0)&(by==0):
  for i in cutlass.range(F,max_items,256,unroll=1):
   mDone1[i]=Int32(0)
@cute.jit
def _uQ(mY:cute.Tensor,mTopkW:cute.Tensor,mNormW:cute.Tensor,mOut:cute.Tensor,mIds:cute.Tensor,mDone1:cute.Tensor,m:Int32,max_items:Int32,eps:Float32,stream):
 _uP(mY,mTopkW,mNormW,mOut,mIds,mDone1,max_items,eps).launch(grid=(m,_o//1024,1),block=(256,1,1),cluster=(1,_o//1024,1),smem=(34+14*_a)*4+144,stream=stream,use_pdl=True)
_g9={}
def _aj(dtype,wide:bool=False):
 return cute.runtime.make_fake_tensor(dtype,(cute.sym_int64()if wide else cute.sym_int(),),stride=(1,),assumed_align=16)
def _kQ():
 return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
def _oy():
 F=_g9.get("combine")
 if F is None:
  F=_g9["combine"]=cute.compile(_uQ,_aj(Float32),_aj(Float32),_aj(Float32),_aj(BFloat16),_aj(Int32),_aj(Int32),Int32(0),Int32(0),Float32(0.0),_kQ(),options="--enable-tvm-ffi")
 return F
_c5=('ws',2,2,4,2,1,4,3,False)
_iG=10
_if=396
_b6="--enable-tvm-ffi"
def _ld(gf=0):
 I=_g9.get(("fused",gf))
 if I is None:
  N,RW,Q,V,Y,PW,Z,F,O=_c5
  I=_g9[("fused",gf)]=cute.compile(_wu,_aj(cutlass.Uint8,True),_aj(cutlass.Uint8),_aj(Float32),_aj(cutlass.BFloat16),_aj(Int32),_aj(cutlass.BFloat16),_aj(cutlass.Uint8,True),_aj(cutlass.Uint8),_aj(Float32),_aj(Float32),_aj(Int32),_aj(Float32),_aj(Int32),_aj(Float32),_aj(Int32),Int32(0),Int32(0),Int32(0),Int32(0),_kQ(),RW,Q,V,Y,Z,F,_e,False,_ae,gf,options=_b6)
 return I
def _wv(cs:dict,spec2,ks:int,late_cap:int):
 _,O,Z,N,Y,PW,PX,V,Q=spec2
 F=late_cap*(_eh//(O*N))*O+2
 I=F*ks*N*Y*4*32
 if cs.get("ks_part")is None or cs["ks_part"].numel()<I:
  cs["ks_part"]=torch.empty(I,dtype=torch.float32,device=cs["inter"].device)
 if cs.get("ks_ticket")is None or cs["ks_ticket"].numel()<F:
  cs["ks_ticket"]=torch.zeros(F,dtype=torch.int32,device=cs["inter"].device)
 return cs["ks_part"],cs["ks_ticket"]
def _ga(cs:dict,spec,ks1:int,cap:int):
 _,Y,Z,O,V,PW,PX,Q,N=spec
 F=cap*Y+2
 I=F*ks1*O*V*4*32
 if cs.get("ks1_part")is None or cs["ks1_part"].numel()<I:
  cs["ks1_part"]=torch.empty(I,dtype=torch.float32,device=cs["inter"].device)
 if cs.get("ks1_ticket")is None or cs["ks1_ticket"].numel()<F:
  cs["ks1_ticket"]=torch.zeros(F,dtype=torch.int32,device=cs["inter"].device)
 return cs["ks1_part"],cs["ks1_ticket"]
def _d16_compile_all():
 _oy()
 _ld()
def _A7(state:dict)->dict:
 _d16_compile_all()
 F=_A6(state)
 _ga(F,_c5,_ae,_if)
 _wv(F,_c5,_e,3)
 return F
def _A6(state:dict)->dict:
 F=state["w13q"].device
 return{"l1":torch.zeros(max(_r2,_gl),dtype=torch.int32,device=F),"inter":torch.empty(_pa*_o,dtype=torch.bfloat16,device=F),}
def _vG(data:_e9,state:dict,gf=0)->torch.Tensor:
 O=state["d16"]
 x=data["hidden_states"].contiguous()
 ah=data["topk_ids"].contiguous().reshape(-1)
 Z=data["topk_weights"].float().contiguous().reshape(-1)
 m=x.shape[0]
 I=m*_a
 F=min(I,min(32,I)+I//_k)
 ae=O["inter"][:I*_o]
 y=torch.empty(I*_o,dtype=torch.float32,device=x.device)
 aj=torch.empty((m,_o),dtype=torch.bfloat16,device=x.device)
 N=min(F,_iG)
 ak,Y=O["ks_part"],O["ks_ticket"]
 ag,V=_ga(O,_c5,_ae,_if)
 Q=F*(_eM*_ae+_eh*_e)//(_c5[1]*_c5[3])
 _ld(gf)(state["w13q"],state["w13s"],state["gs13"],x.reshape(-1),ah,ae,state["w2q"],state["w2s"],state["gs2"],y,O["l1"],ak,Y,ag,V,F,_k,N,min(_if,Q))
 _oy()(y,Z,state["norm_w"],aj.reshape(-1),ah,O["l1"],m,F,_ai)
 return aj
_fq=_o//BK
_d0=BK*2+16
_eP=2*4096//16
_en=_o//16
_Ay,_C2,_zz,_r_=0,8,16,32
_pn=_w*_k
_oF=_aM//32
_jL=(_oF+4)//5
_gn=32+_aM//16
_kW=_oF*32
_go=_kW+_aM
_iz=_go+_gn
_iy=_iz+_gn
_kV=_iy+_gn
_mX=_kV+32
_mW=_mX+4
@cute.jit
def _ys(acc:cute.Tensor,wv:cute.Tensor,sv:cute.Tensor,woff:cutlass.Constexpr,xs:Int32,lane:Int32,mul:Int32,x1_addr:Int32,x1_row0:Int32,MB:cutlass.Constexpr,NTA:cutlass.Constexpr,X1:cutlass.Constexpr):
 for O in cutlass.range_constexpr(2):
  a=[]
  for h in cutlass.range_constexpr(2):
   a.append([_r3(wv[woff+I*4+O*2+h],sv[woff//2+I*2+O],mul,h==1)for I in range(MB)])
  for N in cutlass.range_constexpr(0,NTA,2):
   b=[]
   for u in cutlass.range_constexpr(2):
    if const_expr(N+u<NTA):
     b.append(_m8(xs+((N+u)*8+(lane&7))*_d0+(O*32+(lane>>3)*8)*2))
   for h in cutlass.range_constexpr(2):
    for u in cutlass.range_constexpr(2):
     if const_expr(N+u<NTA):
      for I in cutlass.range_constexpr(MB):
       F=(I*NTA+N+u)*4
       d=_rg(a[h][I],b[u][2*h],b[u][2*h+1],[acc[F],acc[F+1],acc[F+2],acc[F+3]])
       for r in cutlass.range_constexpr(4):
        acc[F+r]=d[r]
def _fN(RW,KW,MB,NT):
 w=KW*RW*MB*_aM
 s=KW*RW*MB*BK
 x=KW*NT*8*_d0
 return w,s,(w+s+x+127)//128*128
def _iM(RW,KW,MB,NT,PX):
 _,_,F=_fN(RW,KW,MB,NT)
 return PX*F+2*PX*8+((KW-1)*RW*MB*NT*4*32*4)
@cute.jit
def _yt(wq:Int64,ws:Int64,x:Int64,route_token:Int32,stages:Int32,full:Int32,empty:Int32,hdr:Int32,state:cute.Tensor,e:Int32,tile:Int32,r0:Int32,nrows:Int32,kb0:Int32,nkb:Int32,wk:Int32,lane:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,DYN:cutlass.Constexpr,EF:cutlass.Constexpr):
 W,S,ah=_fN(RW,KW,MB,NT)
 aj=_fq//KW
 aA=RW*MB*_aM//16
 az=RW*MB*BK//16
 ak=NT*8*8
 Z=(ak+31)//32
 an=Int64(e)*(_fq*U)+tile*(RW*MB)
 O=cute.make_rmem_tensor((Z,),Int64)
 N=cute.make_rmem_tensor((Z,),Int32)
 for j in cutlass.range_constexpr(Z):
  O[j]=x
  N[j]=Int32(0)
 for i in cutlass.range(nkb,unroll=1):
  F=state[0]
  _h(empty+F*8,state[1])
  st=stages+F*ah
  fb=full+F*8
  if lane==0:
   if i==0:
    _x(hdr+F*4,wk)
   _J(fb)
  for V in cutlass.range_constexpr(KW):
   kb=V*aj+kb0+i
   al=an+Int64(kb)*U
   ax=wq+al*_aM
   aq=ws+al*BK
   aw=st+V*(RW*MB*_aM)
   ap=st+W+V*(RW*MB*BK)
   for c in cutlass.range_constexpr(0,aA,32):
    _dw(aw+(c+lane)*16,ax+(c+lane)*16,Int32(16))
   for c in cutlass.range_constexpr(0,az,32):
    _dw(ap+(c+lane)*16,aq+(c+lane)*16,Int32(16))
  if i==0:
   for j in cutlass.range_constexpr(Z):
    c=lane+j*32
    ae=c>>3
    Q=(c<ak)&(ae<nrows)
    I=Int32(0)
    if Q:
     if const_expr(GATED):
      I=_n(route_token+(r0+ae)*4)
     else:
      I=r0+ae
    O[j]=x+(Int64(I)*_o+(c&7)*8)*2
    N[j]=cutlass.select_(Q,Int32(16),Int32(0))
  for V in cutlass.range_constexpr(KW):
   kb=V*aj+kb0+i
   ay=st+W+S+V*(NT*8*_d0)
   for j in cutlass.range_constexpr(Z):
    c=lane+j*32
    _aZ(ay+(c>>3)*_d0+(c&7)*16,O[j]+Int64(kb)*(BK*2),N[j])
  _Y(full+F*8)
  if F+1==PX:
   state[0]=Int32(0)
   state[1]=state[1]^1
  else:
   state[0]=F+1
@cute.jit
def _po(gscale:Int64,out:Int64,yz:Int64,zero:Int32,done1:Int64,part:Int64,ticket:Int64,stages:Int32,full:Int32,empty:Int32,red:Int32,state:cute.Tensor,tile:Int32,e:Int32,item:Int32,r0:Int32,nrows:Int32,nkb:Int32,ks:Int32,slot:Int32,mul:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,NTA:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,WDONE:cutlass.Constexpr,GF:cutlass.Constexpr):
 W,S,ah=_fN(RW,KW,MB,NT)
 aA=_fq//KW
 Q=MB*NTA*4
 CW=RW*KW
 Z,_,_=cute.arch.thread_idx()
 ae=Z//32
 F=Z%32
 g=F>>2
 Y=ae%RW
 V=ae//RW
 an=tile*(RW*MB)+Y*MB
 ap=V*(RW*MB*_aM)+Y*(MB*_aM)+F*16
 al=W+V*(RW*MB*BK)+Y*(MB*BK)+g*8
 ag=W+S+V*(NT*8*_d0)
 O=cute.make_rmem_tensor((Q,),Float32)
 for i in cutlass.range_constexpr(Q):
  O[i]=Float32(0.0)
 wv=cute.make_rmem_tensor((MB*4,),Int32)
 sv=cute.make_rmem_tensor((MB*2,),Int32)
 aw=_d7(gscale+Int64(e)*4)
 for i in cutlass.range(nkb,unroll=1):
  N=state[0]
  _h(full+N*8,state[1])
  st=stages+N*ah
  for mb in cutlass.range_constexpr(MB):
   w4=_c4(st+ap+mb*_aM)
   s2=_ey(st+al+mb*BK)
   for r in cutlass.range_constexpr(4):
    wv[mb*4+r]=w4[r]
   for r in cutlass.range_constexpr(2):
    sv[mb*2+r]=s2[r]
  if const_expr(GF&4):
   _zD(O,wv,sv,st+ag,F,mul,MB,NTA,_d0)
  else:
   _ys(O,wv,sv,0,st+ag,F,mul,Int32(0),Int32(0),MB,NTA,False)
  _hI()
  if F==0:
   _J(empty+N*8)
  if N+1==PX:
   state[0]=Int32(0)
   state[1]=state[1]^1
  else:
   state[0]=N+1
 _rv(O,red,V,Y,F,Int32(CW*32),True,RW,KW,Q)
 if V==0:
  I=Int32(1)
  if const_expr(KS>1 and GATED):
   if slot>=0:
    I=_ru(O,part,ticket,slot*RW+Y,ks,F,KS,Q,MB*NT*4)
  if I!=0:
   _rt(O,aw,out,yz,zero,e,an,r0,nrows,F,MB,NTA,U,GATED,KS>1 and not GATED)
 _M(Int32(1),Int32(CW*32))
 if const_expr(GATED and not WDONE):
  if Z==0:
   _a_(done1+Int64(item)*4,Int32(1))
@cute.jit
def _sa(wk:Int32,tiles:Int32,n_early:Int32,out:cute.Tensor,KW:cutlass.Constexpr,KS:cutlass.Constexpr):
 out[2]=Int32(0)
 out[3]=Int32(_fq//KW)
 out[4]=Int32(-1)
 w=wk
 if const_expr(KS>1):
  if wk>=n_early:
   F=(wk-n_early)//KS
   out[2]=wk-n_early-F*KS
   out[3]=Int32(_fq//(KW*KS))
   out[4]=F
   w=n_early+F
 out[0]=w//tiles
 out[1]=w-out[0]*tiles
@cute.jit
def _nF(mWq:cute.Tensor,mWs:cute.Tensor,mX:cute.Tensor,rt:Int32,mDone1:cute.Tensor,stages:Int32,full:Int32,empty:Int32,hdr:Int32,state:cute.Tensor,wu:cute.Tensor,wk:Int32,tiles:Int32,n_early:Int32,max_items:Int32,tiles1:Int32,lane:Int32,GF:cutlass.Constexpr,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,DYN:cutlass.Constexpr,tag:Int32,EF:cutlass.Constexpr,pre:cute.Tensor,use_pre:Int32):
 _sa(wk,tiles,n_early,wu,KW,KS)
 F=wu[0]
 e=_n(rt+(_go+F)*4)
 N=_n(rt+(_iz+F)*4)
 I=_n(rt+(_iy+F)*4)
 if const_expr(not GATED):
  if lane==0:
   _qj(_g(mDone1),F,tiles1)
  _hI()
 _yt(_g(mWq),_g(mWs),_g(mX),rt+_kW*4,stages,full,empty,hdr,state,e,wu[1],N,I,wu[2]*wu[3],wu[3],tag,lane,U,RW,KW,MB,NT,PX,GATED,DYN,EF)
@cute.jit
def _gE(mGs:cute.Tensor,mOut:cute.Tensor,mYz:cute.Tensor,zero_from:Int32,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,rt:Int32,stages:Int32,full:Int32,empty:Int32,red:Int32,state:cute.Tensor,wu:cute.Tensor,wk:Int32,tiles:Int32,n_early:Int32,max_items:Int32,mul:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,DYN:cutlass.Constexpr,WDONE:cutlass.Constexpr,GF:cutlass.Constexpr):
 _sa(wk,tiles,n_early,wu,KW,KS)
 F=wu[0]
 Q=wu[1]
 e=_n(rt+(_go+F)*4)
 Y=_n(rt+(_iz+F)*4)
 I=_n(rt+(_iy+F)*4)
 O=_g(mTicket)+8
 V=cutlass.select_(F>=zero_from,Int32(1),Int32(0))
 N=(_g(mGs),_g(mOut),_g(mYz),V,_g(mDone1),_g(mPart),O,stages,full,empty,red,state,Q,e,F,Y,I,wu[3],wu[2],wu[4],mul)
 if I<=8:
  _po(*N,U,RW,KW,MB,NT,1,PX,GATED,KS,WDONE,GF)
 else:
  _po(*N,U,RW,KW,MB,NT,2,PX,GATED,KS,WDONE,GF)
@cute.kernel
def _t_(mW13q:cute.Tensor,mW13s:cute.Tensor,mGs13:cute.Tensor,mX:cute.Tensor,mIds:cute.Tensor,mInter:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,mPart1:cute.Tensor,mTicket1:cute.Tensor,max_items:Int32,mul:Int32,late_cap:Int32,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,KS:cutlass.Constexpr,NOWAIT:cutlass.Constexpr,KS1:cutlass.Constexpr,GF:cutlass.Constexpr):
 _H()
 _,_,aN=_fN(RW,KW,MB,NT)
 CW=RW*KW
 aU,_,_=cute.arch.thread_idx()
 aZ,_,_=cute.arch.grid_dim()
 az=cute.arch.make_warp_uniform(aU//32)
 O=aU%32
 a9=cutlass.memory.SmemAllocator()
 V=a9.allocate_array(cutlass.Uint8,num_elems=_iM(RW,KW,MB,NT,PX)+BK,byte_alignment=128).toint()
 rt=a9.allocate_array(Int32,num_elems=_mW,byte_alignment=16).toint()
 ag=V+PX*aN
 ae=ag+PX*8
 aQ=V+PX*aN+2*PX*8
 aP=V+_iM(RW,KW,MB,NT,PX)
 aO=_g(mTicket)
 aY,_,_=cute.arch.block_idx()
 if aU==0:
  for s in cutlass.range_constexpr(PX):
   _L(ag+s*8,Int32(33))
   _L(ae+s*8,Int32(CW))
  cute.arch.mbarrier_init_fence()
 if az==0:
  xl=aY*32+O
  if xl<(mX.shape[0]>>6):
   _oz(_g(mX)+Int64(xl)*128)
 cute.arch.griddepcontrol_wait()
 aT=mIds.shape[0]
 aC=(aT+31)>>5
 for i in cutlass.range(aU,_oF*32,(CW+1)*32,unroll=1):
  _x(rt+i*4,Int32(0))
 am=cute.make_rmem_tensor((_jL,),Int32)
 aM=cute.make_rmem_tensor((_jL,),Int32)
 for k in cutlass.range_constexpr(_jL):
  a7=(az+k*(CW+1))*32+O
  ay=Int32(-1)
  if a7<aT:
   ay=_ge(_g(mIds)+Int64(a7)*4)
  am[k]=cutlass.select_((ay>=0)&(ay<32),ay,Int32(-1))
 cute.arch.barrier()
 for k in cutlass.range_constexpr(_jL):
  aw=az+k*(CW+1)
  aM[k]=Int32(0)
  if aw<aC:
   aF,a5=_pb(cutlass.select_(am[k]>=0,am[k],Int32(255)))
   aM[k]=aF
   if(aF==0)&(am[k]>=0):
    _x(rt+(aw*32+am[k])*4,a5)
 cute.arch.barrier()
 if az==0:
  al=Int32(0)
  for c in cutlass.range(aC,unroll=1):
   au=rt+(c*32+O)*4
   ay=_n(au)
   _x(au,al)
   al=al+ay
  aA=al
  for o in cutlass.range_constexpr(5):
   au=_d8(aA,Int32(1<<o))
   if O>=(1<<o):
    aA=aA+au
  aG=aA-al
  _x(rt+(_kV+O)*4,aG)
  ak=al*32+(31-O)
  for lk in cutlass.range_constexpr(1,6):
   for lj in cutlass.range_constexpr(lk-1,-1,-1):
    a6=_b8(ak,Int32(1<<lj))
    bd=((O>>lj)&1)==((O>>lk)&1)
    ak=cutlass.select_(bd,cutlass.max(ak,a6),cutlass.min(ak,a6))
  aR=ak>>5
  aS=31-(ak&31)
  aI=(aR+_k-1)//_k
  aq=aI
  for o in cutlass.range_constexpr(5):
   au=_d8(aq,Int32(1<<o))
   if O>=(1<<o):
    aq=aq+au
  ax=aq-aI
  ba=_K(aG,aS)
  for k in cutlass.range(aI,unroll=1):
   _x(rt+(_go+ax+k)*4,aS)
   _x(rt+(_iz+ax+k)*4,ba+k*_k)
   _x(rt+(_iy+ax+k)*4,cutlass.min(Int32(_k),aR-k*_k))
  if O==31:
   _x(rt+_mX*4,aq)
 cute.arch.barrier()
 for k in cutlass.range_constexpr(_jL):
  aw=az+k*(CW+1)
  if(aw<aC)&(am[k]>=0):
   a8=_n(rt+(_kV+am[k])*4)+_n(rt+(aw*32+am[k])*4)+aM[k]
   _x(rt+(_kW+a8)*4,(aw*32+O)>>3)
 cute.arch.barrier()
 cute.arch.griddepcontrol_launch_dependents()
 Z=_eP//(RW*MB)
 F=_en//(RW*MB)
 aL=cute.make_rmem_tensor((3,),Int32)
 aL[0]=Int32(0)
 aL[1]=Int32(0)
 aL[2]=Int32(0)
 Q=_n(rt+_mX*4)
 n1=Q*Z
 ah=n1
 aE=Z*1
 n1=ah+(n1-ah)*KS1
 N=Q
 n2=Q*F
 N=Q-late_cap
 if N<0:
  N=Int32(0)
 n2=N*F+(Q-N)*F*KS
 aB=n1+n2
 aJ=Int32(0)
 aK=Int32(0)
 if const_expr(GF&1):
  if Q>=2:
   if _n(rt+_go*4)==_n(rt+(_go+1)*4):
    aJ=Int32(1)
    if N>=2:
     aK=Int32(1)
 wu=cute.make_rmem_tensor((5,),Int32)
 I=cute.make_rmem_tensor((2,),Int32)
 I[0]=Int32(0)
 if az==CW:
  I[1]=Int32(1)
  go=Int32(1)
  aH=Int32(1)
  while go!=0:
   Y=aY
   if aH==0:
    if O==0:
     Y=aZ+_bF(aO,Int32(1))
    Y=_K(Y,Int32(0))
   aW=aH
   aH=Int32(0)
   if const_expr(GF&1):
    if(aJ!=0)&(Y<2*Z):
     Y=(Y&1)*Z+(Y>>1)
    elif(aK!=0)&(Y>=n1)&(Y<n1+2*F):
     Y=n1+((Y-n1)&1)*F+((Y-n1)>>1)
   if Y<n1:
    _nF(mW13q,mW13s,mX,rt,mDone1,V,ag,ae,aP,I,wu,Y,Z,ah,max_items,Z,O,GF,_eP,RW,KW,MB,NT,PX,True,KS1,True,Y,True,aL,aW)
   elif Y<aB:
    _nF(mW2q,mW2s,mInter,rt,mDone1,V,ag,ae,aP,I,wu,Y-n1,F,N*F,max_items,aE,O,GF,_en,RW,KW,MB,NT,PX,False,KS,True,Y,True,aL,Int32(0))
   else:
    an=I[0]
    _h(ae+an*8,I[1])
    if O==0:
     _x(aP+an*4,aB)
     _qE(ag+an*8,Int32(33))
     if _bF(aO+4,Int32(1))==aZ-1:
      _aU(aO,Int32(0))
      _aU(aO+4,Int32(0))
    go=Int32(0)
  _by(0)
 else:
  I[1]=Int32(0)
  go=Int32(1)
  while go!=0:
   an=I[0]
   _h(ag+an*8,I[1])
   Y=_n(aP+an*4)
   if Y<ah:
    _gE(mGs13,mInter,mY,N,mDone1,mPart1,mTicket1,rt,V,ag,ae,aQ,I,wu,Y,Z,ah,max_items,mul,_eP,RW,KW,MB,NT,PX,True,1,True,KS1>1,GF)
   elif Y<n1:
    _gE(mGs13,mInter,mY,N,mDone1,mPart1,mTicket1,rt,V,ag,ae,aQ,I,wu,Y,Z,ah,max_items,mul,_eP,RW,KW,MB,NT,PX,True,KS1,True,KS1>1,GF)
   elif Y<n1+N*F:
    _gE(mGs2,mY,mY,Q,mDone1,mPart,mTicket,rt,V,ag,ae,aQ,I,wu,Y-n1,F,N*F,max_items,mul,_en,RW,KW,MB,NT,PX,False,1,True,False,GF)
   elif Y<aB:
    _gE(mGs2,mY,mY,Q,mDone1,mPart,mTicket,rt,V,ag,ae,aQ,I,wu,Y-n1,F,N*F,max_items,mul,_en,RW,KW,MB,NT,PX,False,KS,True,False,GF)
   else:
    go=Int32(0)
@cute.jit
def _wy(mW13q:cute.Tensor,mW13s:cute.Tensor,mGs13:cute.Tensor,mX:cute.Tensor,mIds:cute.Tensor,mInter:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,mPart1:cute.Tensor,mTicket1:cute.Tensor,max_items:Int32,mul:Int32,late_cap:Int32,grid:Int32,stream,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,MINB:cutlass.Constexpr,KS:cutlass.Constexpr,NOWAIT:cutlass.Constexpr,KS1:cutlass.Constexpr,GF:cutlass.Constexpr=0):
 F=_iM(RW,KW,MB,NT,PX)+BK+128+_mW*4+16
 _t_(mW13q,mW13s,mGs13,mX,mIds,mInter,mW2q,mW2s,mGs2,mY,mDone1,mPart,mTicket,mPart1,mTicket1,max_items,mul,late_cap,RW,KW,MB,NT,PX,KS,NOWAIT,KS1,GF).launch(grid=(grid,1,1),block=((RW*KW+1)*32,1,1),smem=F,stream=stream,use_pdl=True,min_blocks_per_mp=MINB,preferred_smem_carveout=_iH)
@cute.kernel
def _uV(mY:cute.Tensor,mTopkW:cute.Tensor,mNormW:cute.Tensor,mOut:cute.Tensor,mIds:cute.Tensor,mDone1:cute.Tensor,max_items:Int32,eps:Float32):
 _H()
 F,_,_=cute.arch.thread_idx()
 bx,by,_=cute.arch.block_idx()
 gx,gy,_=cute.arch.grid_dim()
 aA=F//32
 ax=F%32
 t=bx
 am=(by*256+F)*4
 Q=cutlass.memory.SmemAllocator()
 N=Q.allocate_array(Int32,num_elems=32,byte_alignment=16).toint()
 Y=Q.allocate_array(Int32,num_elems=_a,byte_alignment=16).toint()
 aj=Q.allocate_array(Float32,num_elems=8*_a,byte_alignment=16).toint()
 ae=Q.allocate_array(Float32,num_elems=4*_a,byte_alignment=16).toint()
 Z=Q.allocate_array(Int64,num_elems=1,byte_alignment=8).toint()
 aq=Q.allocate_array(Float32,num_elems=_a,byte_alignment=16).toint()
 ak=gx*_a
 w=_gX(_g(mNormW)+Int64(am)*4)
 es=cute.make_rmem_tensor((_a,),Int32)
 ag=cute.make_rmem_tensor((_a,),Float32)
 for s in cutlass.range_constexpr(_a):
  es[s]=_ge(_g(mIds)+Int64(t*_a+s)*4)
  ag[s]=_d7(_g(mTopkW)+Int64(t*_a+s)*4)
 if F==0:
  _L(Z,Int32(1))
  _pv(Z,Int32(12*_a))
  cute.arch.mbarrier_init_fence()
 if F<32:
  _x(N+F*4,Int32(0))
 if F<_a:
  _x(Y+F*4,Int32(0))
 cute.arch.barrier()
 for k in cutlass.range_constexpr((_aM+255)//256):
  pp=F+k*256
  if pp<ak:
   v=_ge(_g(mIds)+Int64(pp)*4)
   if(v>=0)&(v<32):
    _hf(N+v*4,Int32(1))
    for s in cutlass.range_constexpr(_a):
     if(v==es[s])&(pp<t*_a+s):
      _hf(Y+s*4,Int32(1))
 cute.arch.barrier()
 if F<32:
  c=_n(N+F*4)
  rc=c
  for o in cutlass.range_constexpr(5):
   a=_d8(rc,Int32(1<<o))
   if F>=(1<<o):
    rc=rc+a
  _x(N+F*4,rc-c)
 cute.arch.barrier()
 I=cute.make_rmem_tensor((_a,),Int32)
 for s in cutlass.range_constexpr(_a):
  I[s]=Int32(-1)
  if(es[s]>=0)&(es[s]<32):
   I[s]=_n(N+es[s]*4)+_n(Y+s*4)
 _jF()
 _kP()
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 yv=cute.make_rmem_tensor((_a*4,),Float32)
 for s in cutlass.range_constexpr(_a):
  for i in cutlass.range_constexpr(4):
   yv[s*4+i]=Float32(0.0)
  if I[s]>=0:
   v4=_gX(_g(mY)+(Int64(I[s])*_o+am)*4)
   for i in cutlass.range_constexpr(4):
    yv[s*4+i]=v4[i]
 for s in cutlass.range_constexpr(_a):
  q=Float32(0.0)
  for i in cutlass.range_constexpr(4):
   u=yv[s*4+i]*w[i]
   q=q+u*u
  for o in cutlass.range_constexpr(5):
   q=q+_f(q,Int32(16>>o))
  if ax==0:
   _ax(aj+(aA*_a+s)*4,q)
 cute.arch.barrier()
 if F<_a:
  q=Float32(0.0)
  for k in cutlass.range_constexpr(8):
   q=q+_aa(aj+(k*_a+F)*4)
  for r in cutlass.range_constexpr(1,4):
   _rC(ae+(by*_a+F)*4,Z,(by+r)&3,q)
  _nI(Z,Int32(0))
  t4=Float32(0.0)
  for r in cutlass.range_constexpr(4):
   t4=t4+cutlass.select_(by==r,q,_aa(ae+(r*_a+F)*4))
  _ax(aq+F*4,t4)
 cute.arch.barrier()
 V=cute.make_rmem_tensor((4,),Float32)
 for i in cutlass.range_constexpr(4):
  V[i]=Float32(0.0)
 for s in cutlass.range_constexpr(_a):
  if I[s]>=0:
   sc=ag[s]*_bf(_aa(aq+s*4)*(1.0/_o)+eps)
   for i in cutlass.range_constexpr(4):
    V[i]=V[i]+yv[s*4+i]*w[i]*sc
 _al(_g(mOut)+(Int64(t)*_o+am)*2,_v(V[0],V[1]),_v(V[2],V[3]))
 if(bx==0)&(by==0):
  for i in cutlass.range(F,max_items,256,unroll=1):
   mDone1[i]=Int32(0)
@cute.jit
def _uW(mY:cute.Tensor,mTopkW:cute.Tensor,mNormW:cute.Tensor,mOut:cute.Tensor,mIds:cute.Tensor,mDone1:cute.Tensor,m:Int32,max_items:Int32,eps:Float32,stream):
 _uV(mY,mTopkW,mNormW,mOut,mIds,mDone1,max_items,eps).launch(grid=(m,_o//1024,1),block=(256,1,1),cluster=(1,_o//1024,1),smem=(34+14*_a)*4+144,stream=stream,use_pdl=True)
_ha={}
def _oG():
 F=_ha.get("combine")
 if F is None:
  F=_ha["combine"]=cute.compile(_uW,_aj(Float32),_aj(Float32),_aj(Float32),_aj(BFloat16),_aj(Int32),_aj(Int32),Int32(0),Int32(0),Float32(0.0),_kQ(),options="--enable-tvm-ffi")
 return F
def _lh(gf=0):
 I=_ha.get(("fused",gf))
 if I is None:
  N,RW,Q,V,Y,PW,Z,F,O=_c5
  I=_ha[("fused",gf)]=cute.compile(_wy,_aj(cutlass.Uint8,True),_aj(cutlass.Uint8),_aj(Float32),_aj(cutlass.BFloat16),_aj(Int32),_aj(cutlass.BFloat16),_aj(cutlass.Uint8,True),_aj(cutlass.Uint8),_aj(Float32),_aj(Float32),_aj(Int32),_aj(Float32),_aj(Int32),_aj(Float32),_aj(Int32),Int32(0),Int32(0),Int32(0),Int32(0),_kQ(),RW,Q,V,Y,Z,F,_e,False,_ae,gf,options=_b6)
 return I
def _wz(cs:dict,spec2,ks:int,late_cap:int):
 _,O,Z,N,Y,PW,PX,V,Q=spec2
 F=late_cap*(_en//(O*N))*O+2
 I=F*ks*N*Y*4*32
 if cs.get("ks_part")is None or cs["ks_part"].numel()<I:
  cs["ks_part"]=torch.empty(I,dtype=torch.float32,device=cs["inter"].device)
 if cs.get("ks_ticket")is None or cs["ks_ticket"].numel()<F:
  cs["ks_ticket"]=torch.zeros(F,dtype=torch.int32,device=cs["inter"].device)
 return cs["ks_part"],cs["ks_ticket"]
def _d32_compile_all():
 _oG()
 _lh()
def _Bg(state:dict)->dict:
 _d32_compile_all()
 F=_Bf(state)
 _ga(F,_c5,_ae,_if)
 _wz(F,_c5,_e,3)
 if _f7&4 and"g16_kp"not in state:
  state["g16_kp"]=(_ho(state["w13q"]),_ho(state["w2q"]))
 return F
def _Bf(state:dict)->dict:
 F=state["w13q"].device
 return{"l1":torch.zeros(max(_r_,_gn),dtype=torch.int32,device=F),"inter":torch.empty(_pn*_o,dtype=torch.bfloat16,device=F),}
def _vO(data:_e9,state:dict,gf=0)->torch.Tensor:
 O=state["d32"]
 x=data["hidden_states"].contiguous()
 ah=data["topk_ids"].contiguous().reshape(-1)
 Z=data["topk_weights"].float().contiguous().reshape(-1)
 m=x.shape[0]
 I=m*_a
 F=min(I,min(32,I)+I//_k)
 ae=O["inter"][:I*_o]
 y=torch.empty(I*_o,dtype=torch.float32,device=x.device)
 ak=torch.empty((m,_o),dtype=torch.bfloat16,device=x.device)
 N=min(F,_co)
 al,Y=O["ks_part"],O["ks_ticket"]
 ag,V=_ga(O,_c5,_ae,_if)
 Q=F*(_eP*_ae+_en*_e)//(_c5[1]*_c5[3])
 aj=state["g16_kp"]if gf&4 else(state["w13q"],state["w2q"])
 _lh(gf)(aj[0],state["w13s"],state["gs13"],x.reshape(-1),ah,ae,aj[1],state["w2s"],state["gs2"],y,O["l1"],al,Y,ag,V,F,_k,N,min(_if,Q))
 _oG()(y,Z,state["norm_w"],ak.reshape(-1),ah,O["l1"],m,F,_ai)
 return ak
def _nJ(width):
 return cute.runtime.make_fake_tensor(cutlass.BFloat16,(cute.sym_int(),width),stride=(cute.sym_int64(divisibility=8),1),assumed_align=16)
def _ja():
 return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(),cutlass.BFloat16,num_bits_per_copy=128)
_fc,_aS,_ar=128,128,64
_bs=_o//_ar
_bL=_fc//16
_ak,_af=512,64
_y,_S=_bL*_ak,_bL*_af
_gG,_jQ=2*_o//16,_o//16
_b=2
_uk=2*_aS
_qH,_Bu=(16,32,48,64,96,128),(64,128,256)
_dW,_gZ=_gG//_bL//_b,_jQ//_bL//_b
_ul=_gG//_bL
_sl,_sm,_il,_c9=0,1,2,8
_lj=32*1024
_gr=272
_hX=8*_gr
_fE=BK*_ar*2
_g0=BK//4
_hW,_eA,_bV=4,5,288
_V=12
_l4=_b*_e
_dy=_o//(_e*256)
_pz,_oO,_pA,_qG,_pB,_kt=98304,98368,98432,98464,98720,99232
@dsl_user_op
def _eT(bar:Int32,parity:Int32,*,loc=None,ip=None):
 _r(None,[_i(bar,Int32),_i(parity,Int32)],"{\n\t.reg .pred q;\n\tWAIT:\n\t""mbarrier.try_wait.parity.shared::cta.b64 q, [$0], $1;\n\t""@!q bra WAIT;\n\t}","r,r",side_effects=True)
@dsl_user_op
def _fQ(bar:Int32,p:Int32,*,loc=None,ip=None):
 _r(None,[_i(bar,Int32),_i(p,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.u32 p, $1, 0;\n\t@p mbarrier.arrive.shared::cta.b64 _, [$0];\n\t}","r,r",side_effects=True)
@dsl_user_op
def _dj(w:Int32,mul:Int32,high:cutlass.Constexpr,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(w,Int32),_i(mul,Int32)],"{\n\t.reg .b32 s;\n\tprmt.b32 s, $1, 0, "+("0x4342"if high else"0x4140")+";\n\t""mad.lo.u32 $0, s, $2, 0x76807680;\n\t}","=r,r,r"))
@dsl_user_op
def _ib(q:Int32,s:Int32,m26:Int32,*,loc=None,ip=None):
 F=_da("0x4140")
 for o,n in(("prmt.b32 s, $5, 0, 0x4140;\n\t",""),("mad.lo.u32 s, s, $6, 0x76807680;\n\t","mov.b32 s, $5;\n\t"),("mul.lo.u32 t1, t1, 4228;","mul.lo.u32 t1, t1, $6;")):
  assert F.count(o)==1,o
  F=F.replace(o,n)
 N=_r(llvm.StructType.get_literal([_MT.i32()]*4),[_i(q,Int32),_i(s,Int32),_i(m26,Int32)],F,"=r,=r,=r,=r,r,r,r")
 return _au(N,Int32,4)
@dsl_user_op
def _an(dst_smem:Int32,src_gmem:Int64,nbytes:Int32,mbar_smem:Int32,*,loc=None,ip=None):
 _r(None,[_i(dst_smem,Int32),_i(src_gmem,Int64),_i(nbytes,Int32),_i(mbar_smem,Int32)],"{\n\t.reg .b64 pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 0f3F800000;\n\t""cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1], $2, [$3], pol;""\n\t}","r,l,r,r",side_effects=True)
@dsl_user_op
def _iQ(rank:Int32,lane:Int32,counter:Int64,bar:Int32,slot:Int32,parity:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(rank,Int32),_i(lane,Int32),_i(counter,Int64),_i(bar,Int32),_i(slot,Int32),_i(parity,Int32)],"{\n\t.reg .pred p, q;\n\t.reg .b32 v, a, b;\n\t""setp.ne.u32 p, $1, 0;\n\t@p bra.uni TAKE;\n\t""setp.eq.u32 q, $2, 0;\n\tmov.u32 v, 0;\n\t""@q atom.global.add.u32 v, [$3], 1;\n\t""@q mapa.shared::cluster.u32 a, $5, 1;\n\t@q mapa.shared::cluster.u32 b, $4, 1;\n\t""@q st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [a], v, [b];\n\t""shfl.sync.idx.b32 $0, v, 0, 0x1f, 0xffffffff;\n\tbra.uni DONE;\n\t""TAKE:\n\tsetp.eq.u32 q, $2, 0;\n\t@q mbarrier.arrive.expect_tx.shared::cta.b64 _, [$4], 4;\n\t""WAIT:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$4], $6;\n\t""@!q bra WAIT;\n\tld.shared.u32 $0, [$5];\n\t""DONE:\n\t}","=r,r,r,l,r,r,r",side_effects=True))
@dsl_user_op
def _jR(la:Int32,bar:Int32,v,*,loc=None,ip=None):
 _r(None,[_i(la,Int32),_i(bar,Int32)]+[_i(x,Float32)for x in v],"{\n\t.reg .b32 a, b;\n\tmapa.shared::cluster.u32 a, $0, 0;\n\tmapa.shared::cluster.u32 b, $1, 0;\n\t""st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$2, $3, $4, $5}, [b];\n\t""add.u32 a, a, 16;\n\t""st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$6, $7, $8, $9}, [b];\n\t}","r,r,f,f,f,f,f,f,f,f",side_effects=True)
@dsl_user_op
def _jS(bar:Int32,parity:Int32,*,loc=None,ip=None):
 _r(None,[_i(bar,Int32),_i(parity,Int32)],"{\n\t.reg .pred q;\n\tWAIT:\n\t""mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$0], $1;\n\t""@!q bra WAIT;\n\t}","r,r",side_effects=True)
@dsl_user_op
def _cf(bar:Int32,slot:Int32,parity:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(bar,Int32),_i(slot,Int32),_i(parity,Int32)],"{\n\t.reg .pred q;\n\tWAIT:\n\t""mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$1], $3;\n\t""@!q bra WAIT;\n\tld.shared.u32 $0, [$2];\n\t}","=r,r,r,r",side_effects=True))
@dsl_user_op
def _gf(bar:Int32,slot:Int32,lane:Int32,cu:Int32,e:Int32,r0:Int32,nrows:Int32,*,loc=None,ip=None):
 _r(None,[_i(bar,Int32),_i(slot,Int32),_i(lane,Int32),_i(cu,Int32),_i(e,Int32),_i(r0,Int32),_i(nrows,Int32)],"{\n\t.reg .pred p;\n\tsetp.eq.u32 p, $2, 0;\n\t""@p st.shared.v4.u32 [$1], {$3, $4, $5, $6};\n\t""@p mbarrier.arrive.shared::cta.b64 _, [$0];\n\t}","r,r,r,r,r,r,r",side_effects=True)
@dsl_user_op
def _i_(v:Int32,x:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(v,Int32),_i(x,Int32)],"{\n\t.reg .pred p;\n\t.reg .b32 b;\n\tsetp.le.s32 p, $1, $2;\n\t""vote.sync.ballot.b32 b, p, 0xffffffff;\n\tpopc.b32 $0, b;\n\t}","=r,r,r",side_effects=True))
@dsl_user_op
def _oP(v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(v,Int32)],"{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $1, 0xffffffff;\n\t""mov.u32 l, %lanemask_lt;\n\tand.b32 m, m, l;\n\tpopc.b32 $0, m;\n\t}","=r,r",side_effects=True))
@dsl_user_op
def _fR(v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_MT.i32(),[_i(v,Int32)],"{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\t""shr.u32 n, n, 16;\n\tadd.u32 $0, n, $1;\n\t}","=r,r",side_effects=True))
@cute.jit
def _d2(rows:Int32,bw:cutlass.Constexpr)->Int32:
 k=Int32(0)
 k=cutlass.select_(rows<=8,Int32(2),cutlass.select_(rows<=16,Int32(6),cutlass.select_(rows<=32,Int32(7),cutlass.select_(rows<=64,Int32(8),cutlass.select_(rows<=96,Int32(3),Int32(5))))))
 return k
def _eB(widths):
 return(8,46)
@cute.jit
def _wC(dsc:Int32,atom_y:cute.CopyAtom,ys:cute.Tensor,yg:cute.Tensor,atom_i:cute.CopyAtom,is_:cute.Tensor,ig:cute.Tensor,meta:Int64,lane:Int32,EBOX:cutlass.Constexpr):
 cpasync.prefetch_descriptor(atom_y)
 cpasync.prefetch_descriptor(atom_i)
 cute.arch.barrier_arrive(barrier_id=_eA,number_of_threads=_bV)
 n=Int32(0)
 while n>=0:
  cute.arch.barrier(barrier_id=_hW,number_of_threads=_bV)
  r,n,F,q=_A(dsc)
  O=1+(F>>17)
  F=F&0x1FFFF
  if n>=0:
   for t in cutlass.range(O,unroll=1):
    if F>=0x10000:
     for k in cutlass.range(cutlass.min((n+7)//8,EBOX//2),unroll=1):
      for c in cutlass.range_constexpr(2):
       cute.copy(atom_y,ys[(None,t*_g0+2*k+c)],yg[(None,r//8+k,2*(F-0x10000+t)+c)])
    else:
     for k in cutlass.range((n+7)//8,unroll=1):
      cute.copy(atom_i,is_[(None,t*_g0+k)],ig[(None,r//8+k,F+t)])
   cute.arch.cp_async_bulk_commit_group()
   _fO()
   cute.arch.sync_warp()
   cute.arch.barrier_arrive(barrier_id=_eA,number_of_threads=_bV)
   if q>=0:
    _gq()
    cute.arch.fence_proxy("async.global")
    cute.arch.sync_warp()
    if lane==0:
     _a_(meta+Int64(_c9+q)*4,Int32(O))
     if(F>=0x10000)&(n>128):
      _a_(meta+Int64(_c9+q+1)*4,Int32(1))
 _gq()
@cute.kernel
def _te(mX:cute.Tensor,mIds:cute.Tensor,mLs:cute.Tensor,mPair:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,mXg:cute.Tensor,max_chunks:Int32,bw:cutlass.Constexpr):
 Z,_,_=cute.arch.thread_idx()
 F=cute.arch.lane_idx()
 aP=cute.arch.warp_idx()
 O,_,_=cute.arch.block_idx()
 ak=mX.shape[0]
 aL=cutlass.utils.SmemAllocator()
 Y=aL.allocate_tensor(Int32,cute.make_layout((_a,_b)),byte_alignment=16)
 aj=aL.allocate_tensor(Int32,cute.make_layout(2*_l),byte_alignment=16)
 if Z<2*_l:
  aj[Z]=0
 cute.arch.barrier()
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 aE=_ja()
 ba=cute.make_tiled_copy_tv(aE,cute.make_layout(_w),cute.make_layout(8)).get_slice(Z)
 xs=[]
 for r in cutlass.range_constexpr(_b):
  bo=ba.partition_S(mX[cutlass.min(O*_b+r,ak-1),None])
  aN=cute.make_rmem_tensor_like(bo)
  _pr(mX,cutlass.min(O*_b+r,ak-1),Z,aN)
  xs.append(aN)
 ls=_bP(_g(mLs))
 aW=_g(mIds)
 a6=O*(_b*_a)+F
 a4=Int32(-1)
 if(aP==0)&(F<_b*_a)&(a6<mIds.shape[0]):
  a4=_bP(aW+Int64(a6)*4)
 h=aj.iterator.toint()
 n4=mIds.shape[0]//4
 aQ=O*(_b*_a//4)
 for i0 in cutlass.range(Z,n4,_w*_e,unroll=1):
  vs=[_kl(aW+Int64(i0+gk*_w)*16,cutlass.select_(i0+gk*_w<n4,Int32(1),Int32(0)))for gk in range(_e)]
  for gk in cutlass.range_constexpr(_e):
   for gj in cutlass.range_constexpr(4):
    le=vs[gk][gj]-ls
    if(le>=0)&(le<_l):
     _fP(h+le*4,Int32(1))
     if i0+gk*_w<aQ:
      _fP(h+(_l+le)*4,Int32(1))
 cute.arch.barrier()
 if aP==0:
  c=aj[F]
  nc=(c+_aS-1)//_aS
  pc=nc*_aS
  rc=pc
  Q=(c+bw-1)//bw
  qc=Q
  for o in cutlass.range_constexpr(5):
   a=_eS(rc,Int32(1<<o))
   b=_eS(qc,Int32(1<<o))
   if F>=(1<<o):
    rc=rc+a
    qc=qc+b
  al=rc-pc
  I=qc-Q
  aK=F%_a
  t=O*_b+F//_a
  aI=(F<_a*_b)&(t<ak)
  e=Int32(-1)
  if aI:
   e=a4-ls
  aw=(e>=0)&(e<_l)
  bE=_aR(Int32(-1),al+aj[_l+F],Int32(cutlass.select_(aw,e,Int32(0))))
  bi=_oP(e)
  am=Int32(-1)
  if aw:
   am=bE+bi
  if aI:
   mPair[t*_a+aK]=am
  if F<_a*_b:
   Y[aK,F//_a]=am
  N=const_expr(BK)
  u1=Q*_dW-cutlass.select_((Q>0)&(c-(Q-1)*bw<=N),Int32(_dW//2),Int32(0))
  uc=u1
  for o in cutlass.range_constexpr(5):
   a=_eS(uc,Int32(1<<o))
   if F>=(1<<o):
    uc=uc+a
  n1=_aR(Int32(-1),uc,Int32(31))
  V=cutlass.max(Q-1,Int32(0))
  au=_d2(c-V*bw,bw)
  bH=cutlass.select_(Q>0,cutlass.select_(c-V*bw<=N,Int32(_gZ//2),Int32(_gZ)),Int32(0))
  az=cutlass.select_(Q>0,cutlass.select_(c-V*bw<=N,Int32(_dW//2),Int32(_dW)),Int32(0))
  aO=_g(mChunks)+Int64(max_chunks)*(_e*4)
  ax=cutlass.select_((Q>0)&(c-V*bw<=8),Int32(_gZ//2),Int32(0))
  for o in(16,8,4,2,1):
   ax=ax+cute.arch.shuffle_sync_bfly(ax,offset=o)
  ae=cutlass.select_((Q>0)&(c-V*bw>8)&(c-V*bw<=N),az,Int32(0))
  for o in(16,8,4,2,1):
   ae=ae+cute.arch.shuffle_sync_bfly(ae,offset=o)
  k1=cutlass.max(Int32(1),(3*n1)//(4*cutlass.max(ae,Int32(1))))
  aY=cutlass.max(k1-1,Int32(1))
  bd,_,_=cute.arch.grid_dim()
  for qq in cutlass.range(O,_aR(Int32(-1),qc,Int32(31)),bd,unroll=1):
   ee=_i_(qc,qq)
   k=qq-_aR(Int32(-1),I,ee)
   rq=cutlass.min(bw,_aR(Int32(-1),c,ee)-k*bw)
   a5=_aR(Int32(-1),al,ee)+k*bw
   aZ=_d2(rq,bw)
   aM=(rq>8)&(rq<=N)
   a7=c-V*bw
   a9=(Q>0)&(a7>8)&(a7<=N)
   aD=a9&((au>aZ)|((au==aZ)&(I+Q-1<qq)))
   ag=(Q>0)&(I+Q-1<qq)
   aq=cutlass.select_(aM,cutlass.select_(aD,az,Int32(0)),cutlass.select_(a9,az,cutlass.select_(ag,az,Int32(0)))+cutlass.min(cutlass.max(qq-I,Int32(0)),V)*_dW)
   for o in(16,8,4,2,1):
    aq=aq+cute.arch.shuffle_sync_bfly(aq,offset=o)
   u0=aq
   nu=cutlass.select_(rq<=N,Int32(_dW//2),Int32(_dW))
   aV=(qq<<8)|cutlass.select_(rq<=N,Int32(0x40),Int32(0))
   kq=_d2(rq,bw)
   aH=_d2(Int32(bw),bw)
   ct=cutlass.select_(aH>kq,V,cutlass.select_(aH==kq,cutlass.min(cutlass.max(qq-I,Int32(0)),V),Int32(0)))*_gZ
   ct=ct+cutlass.select_((au>kq)|((au==kq)&(I+Q-1<qq)),bH,Int32(0))
   for o in(16,8,4,2,1):
    ct=ct+cute.arch.shuffle_sync_bfly(ct,offset=o)
   o2=ct
   aM=(rq>8)&(rq<=N)
   ci=u0+F
   oi=ci-ae
   am=cutlass.select_(aM,ci*k1,cutlass.select_(oi<(k1-1)*ae,(oi//aY)*k1+1+oi%aY,oi+ae))
   if F<nu:
    _fb(aO+Int64(am)*16,aV|F,ee,a5,rq)
   if F<nu//2:
    _fb(aO+Int64(n1+o2+F)*16,aV|0x80|F,ee,a5,rq)
  if O==0:
   for k in cutlass.range(Q,unroll=1):
    mChunks[I+k]=F
    mChunks[max_chunks+I+k]=al+k*bw
    mChunks[2*max_chunks+I+k]=cutlass.min(bw,c-k*bw)
   if F==31:
    mMeta[_sl]=qc
    mMeta[_sm]=rc
    mMeta[_il]=0
    mMeta[_aq]=uc+uc//2
    mMeta[_e]=ax
 if O==0:
  for q in cutlass.range(Z,2*max_chunks,_w,unroll=1):
   mMeta[_c9+q]=0
 cute.arch.barrier()
 for r in cutlass.range_constexpr(_b):
  for s in cutlass.range_constexpr(_a):
   a8=Y[s,r]
   if a8>=0:
    cute.copy(aE,xs[r],ba.partition_D(mXg[a8,None]))
 cute.arch.fence_proxy("async.global")
@cute.jit
def _tf(mX:cute.Tensor,mIds:cute.Tensor,mLs:cute.Tensor,mPair:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,mXg:cute.Tensor,max_chunks:Int32,n_ctas:Int32,stream,bw:cutlass.Constexpr):
 _te(mX,mIds,mLs,mPair,mMeta,mChunks,mXg,max_chunks,bw).launch(grid=(n_ctas,1,1),block=(_w,1,1),min_blocks_per_mp=2,stream=stream,use_pdl=True)
def _bd(n):
 return sm90_utils.make_trivial_tiled_mma(BFloat16,BFloat16,OperandMajorMode.K,OperandMajorMode.K,Float32,(2,1,1),(64,n),warpgroup.OperandSource.RMEM)
@cute.kernel
def _um(atom_xg:cute.CopyAtom,tXg:cute.Tensor,atom_in:cute.CopyAtom,tIn:cute.Tensor,atom_xg2:cute.CopyAtom,tXg2:cute.Tensor,atom_in2:cute.CopyAtom,tIn2:cute.Tensor,mXg:cute.Tensor,mW13q:cute.Tensor,mW13s:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,max_chunks:Int32,sB_layout_staged:cute.ComposedLayout,sBw_layout_staged:cute.ComposedLayout,atom_ys:cute.CopyAtom,tYs:cute.Tensor,atom_is:cute.CopyAtom,tIs:cute.Tensor,sE_layout:cute.ComposedLayout,storage_cls:cutlass.Constexpr,widths:cutlass.Constexpr):
 PX=_eB(widths)[0]
 az=_eB(widths)[1]
 aM,_,_=cute.arch.thread_idx()
 bK,_,_=cute.arch.block_idx()
 ax=cute.arch.make_warp_uniform(cute.arch.warp_idx())
 O=cute.arch.lane_idx()
 N=cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
 if ax==0:
  cpasync.prefetch_descriptor(atom_xg)
  cpasync.prefetch_descriptor(atom_in)
  cpasync.prefetch_descriptor(atom_xg2)
  cpasync.prefetch_descriptor(atom_in2)
 bA=cutlass.memory.SmemAllocator()
 F=bA.allocate(storage_cls)
 sB=F.sB.get_tensor(sB_layout_staged.outer,swizzle=sB_layout_staged.inner)
 aF=F.sB.get_tensor(sBw_layout_staged.outer,swizzle=sBw_layout_staged.inner)
 Q=F.sW.data_ptr().toint()
 al=F.sB.data_ptr().toint()
 if aM==0:
  for i in cutlass.range_constexpr(_e):
   cute.arch.mbarrier_init(F.ubar.data_ptr()+i,1)
   cute.arch.mbarrier_init(F.ibar.data_ptr()+i,1)
  cute.arch.mbarrier_init(F.kbar.data_ptr(),1)
  for i in cutlass.range_constexpr(4):
   cute.arch.mbarrier_init(F.cvbar.data_ptr()+i,64)
   cute.arch.mbarrier_init(F.sfbar.data_ptr()+i,8)
  cute.arch.mbarrier_init_fence()
 bd=F.ubar.data_ptr().toint()
 aE=F.ibar.data_ptr().toint()
 aC=F.uinf.data_ptr().toint()
 bu=F.ucu.data_ptr().toint()
 a6=F.kbar.data_ptr().toint()
 ak=pipeline.PipelineTmaAsync.create(barrier_storage=F.mbar.data_ptr(),num_stages=PX,producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread,_b*8),tx_count=_aS*_ar*2+_y+_S,cta_layout_vmnk=cute.make_layout((1,_b,1,1)),defer_sync=True,)
 pipeline.pipeline_init_arrive(cluster_shape_mn=(_b,1),is_relaxed=True)
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 pipeline.pipeline_init_wait(cluster_shape_mn=(_b,1))
 aw=_g(mMeta)
 aX=_g(mChunks)
 aT=_bP(aw+_aq*4)
 aA=Int32(0)
 a4,_,_=cute.arch.grid_dim()
 aA=cutlass.min(_bP(aw+_e*4),a4//_b)
 bB=aX+Int64(max_chunks)*(_e*4)
 if ax<4:
  cute.arch.warpgroup_reg_dealloc(40)
  if(ax==1)|(ax==3):
   _tP(Q,al,F.sq.data_ptr().toint(),F.cvbar.data_ptr().toint(),F.sfbar.data_ptr().toint(),F.mbar.data_ptr().toint(),aE,aC,(ax//2)*32+O,PX)
  if ax==2:
   sE=F.sE.get_tensor(sE_layout.outer,swizzle=sE_layout.inner)
   ys,yg=cpasync.tma_partition(atom_ys,0,cute.make_layout(1),cute.group_modes(sE,0,2),cute.group_modes(cute.local_tile(tYs,(8,64),(None,None)),0,2))
   bF,ig=cpasync.tma_partition(atom_is,0,cute.make_layout(1),cute.group_modes(sE,0,2),cute.group_modes(cute.local_tile(tIs,(8,64),(None,None)),0,2))
   _wC(F.edsc.data_ptr().toint(),atom_ys,ys,yg,atom_is,bF,ig,aw,O,az)
  if ax==0:
   I=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer,PX)
   Z=Int32(0)
   cu=_iQ(N,O,aw+_il*4,bd+(Z%_e)*8,bu+(Z%_e)*4,(Z//_e)%2)
   ba=cutlass.min(aA,Int32(_a))
   while cu<aT+aA+2*ba:
    bD=cu
    cs=cu-(aT-aA)
    hs=cs-2*(aA-ba)
    cu=cutlass.select_(cs>=0,aT-aA+cutlass.select_(hs>=0,aA-ba+(hs>>2),cs>>1),cu)
    Y,e,r0,aj=_jO(bB+Int64(cu)*16)
    cu=bD
    Y=cutlass.select_(cs>=0,cutlass.select_(hs>=0,(Y&-128)|0x30|((hs&1)<<6)|((Y&0x3F)*2+((hs>>1)&1)),(Y&-64)|0x20|((Y&0x3F)*2+(cs&1))),Y)
    aB=(Y&0xA0)==0xA0
    hf=(Y&0xB0)==0xB0
    g2=(Y&0x80)!=0
    q=Y>>8
    ah=cutlass.select_(aB,Y&0x0F,(Y&0x3F)*_b+N)
    _gf(aE+(Z%_e)*8,aC+(Z%_e)*16,O,Y,e,r0,aj)
    if g2:
     while _ez(aw+Int64(_c9+q)*4)<_ul:
      _bK(Int32(128))
     cute.arch.fence_proxy("async.global")
    an=_gG
    wq=_g(mW13q)
    ws=_g(mW13s)
    if g2:
     an=_jQ
     wq=_g(mW2q)
     ws=_g(mW2s)
    aG=Int64(e)*_bs*an+ah*_bL
    if hf:
     a8=N*(_bs//4)
     bz=aG+Int64(ah*_bL)+Int64(((Y>>6)&1)*_bL)
     for a9 in cutlass.range(Int32(_bs//4),unroll=1):
      kp=a8+a9
      ak.sync_object_empty.wait(I.index,I.phase)
      ae=ak.producer_get_barrier(I).toint()
      xs=al+I.index*(_aS*_ar*2)
      if O==0:
       _ac(ae,Int32(2*(_y+_S))+aj*(2*_ar*2))
       au=bz+Int64(2*kp)*an
       for hb in cutlass.range_constexpr(2):
        ap=Q+I.index*(_y+_S)
        if const_expr(hb>0):
         ap=xs+_hX
        aP=au+Int64(hb)*an
        _an(ap,wq+aP*_ak,Int32(_y),ae)
        _an(ap+_y,ws+aP*_af,Int32(_S),ae)
      if O<aj:
       _a3(xs+O*_gr,_g(mInter)+(Int64(r0+O)*_o+2*kp*_ar)*2,Int32(2*_ar*2),ae)
      I.advance()
    elif aj<=8:
     bo=_g(mXg)
     if g2:
      bo=_g(mInter)
     a8=cutlass.select_(aB,N*(_bs//4),Int32(0))
     for a9 in cutlass.range(cutlass.select_(aB,Int32(_bs//4),Int32(_bs//2)),unroll=1):
      kp=a8+a9
      ak.sync_object_empty.wait(I.index,I.phase)
      ae=ak.producer_get_barrier(I).toint()
      xs=al+I.index*(_aS*_ar*2)
      if O==0:
       _ac(ae,Int32(4*(_y+_S))+aj*(2*_ar*2))
       au=aG+Int64(ah*_bL)+Int64(2*kp)*an
       for hb in cutlass.range_constexpr(4):
        ap=Q+I.index*(_y+_S)
        if const_expr(hb>0):
         ap=xs+_hX+(hb-1)*(_y+_S)
        aP=au+Int64((hb//2)*_bL)+Int64(hb%2)*an
        _an(ap,wq+aP*_ak,Int32(_y),ae)
        _an(ap+_y,ws+aP*_af,Int32(_S),ae)
      if O<aj:
       _a3(xs+O*_gr,bo+(Int64(r0+O)*_o+2*kp*_ar)*2,Int32(2*_ar*2),ae)
      I.advance()
    elif aj<=BK:
     br=cute.group_modes(cute.local_tile(sB,(BK,_ar,PX),(0,0,0)),0,2)
     aK,aI=cpasync.tma_partition(atom_xg2,N,cute.make_layout(_b),br,cute.group_modes(cute.local_tile(tXg2,(BK,_ar),(r0//BK,None)),0,2))
     aL,aJ=cpasync.tma_partition(atom_in2,N,cute.make_layout(_b),br,cute.group_modes(cute.local_tile(tIn2,(BK,_ar),(r0//BK,None)),0,2))
     for kb in cutlass.range(_bs,unroll=1):
      ak.sync_object_empty.wait(I.index,I.phase)
      ak.sync_object_full.arrive_and_expect_tx(I.index,_fE+2*(_y+_S))
      ae=ak.producer_get_barrier(I)
      if O==0:
       au=aG+Int64(ah*_bL)+Int64(kb)*an
       ap=Q+I.index*(_y+_S)
       xt=al+I.index*(_aS*_ar*2)+_fE
       _an(ap,wq+au*_ak,Int32(_y),ae.toint())
       _an(ap+_y,ws+au*_af,Int32(_S),ae.toint())
       _an(xt,wq+(au+_bL)*_ak,Int32(_y),ae.toint())
       _an(xt+_y,ws+(au+_bL)*_af,Int32(_S),ae.toint())
      if g2:
       cute.copy(atom_in2,aJ[(None,kb)],aL[(None,I.index)],tma_bar_ptr=ae,mcast_mask=cutlass.Int16((1<<_b)-1))
      else:
       cute.copy(atom_xg2,aI[(None,kb)],aK[(None,I.index)],tma_bar_ptr=ae,mcast_mask=cutlass.Int16((1<<_b)-1))
      I.advance()
    else:
     aK,aI=cpasync.tma_partition(atom_xg,N,cute.make_layout(_b),cute.group_modes(sB,0,2),cute.group_modes(cute.local_tile(tXg,(_aS,_ar),(r0//_aS,None)),0,2))
     aL,aJ=cpasync.tma_partition(atom_in,N,cute.make_layout(_b),cute.group_modes(sB,0,2),cute.group_modes(cute.local_tile(tIn,(_aS,_ar),(r0//_aS,None)),0,2))
     for kb in cutlass.range(_bs,unroll=1):
      ak.producer_acquire(I)
      ae=ak.producer_get_barrier(I)
      if O==0:
       au=aG+Int64(kb)*an
       ap=Q+I.index*(_y+_S)
       _an(ap,wq+au*_ak,Int32(_y),ae.toint())
       _an(ap+_y,ws+au*_af,Int32(_S),ae.toint())
      if g2:
       cute.copy(atom_in,aJ[(None,kb)],aL[(None,I.index)],tma_bar_ptr=ae,mcast_mask=cutlass.Int16((1<<_b)-1))
      else:
       cute.copy(atom_xg,aI[(None,kb)],aK[(None,I.index)],tma_bar_ptr=ae,mcast_mask=cutlass.Int16((1<<_b)-1))
      ak.producer_commit(I)
      I.advance()
    Z=Z+1
    cu=_iQ(N,O,aw+_il*4,bd+(Z%_e)*8,bu+(Z%_e)*4,(Z//_e)%2)
   _gf(aE+(Z%_e)*8,aC+(Z%_e)*16,O,Int32(-1),Int32(0),Int32(0),Int32(0))
   ak.producer_tail(I)
 else:
  cute.arch.warpgroup_reg_alloc(232)
  am=_mx_dc.replace(ak,is_signaling_thread=_fR(O&0x1E)==0,consumer_mask=_fR(O&1))
  rb=ax-4
  ag=Int32(0)
  aU=Int32(0)
  Z=Int32(0)
  Y=_cf(aE+(Z%_e)*8,aC+(Z%_e)*16,(Z//_e)%2)
  while Y>=0:
   g2=(Y&0x80)!=0
   q=Y>>8
   aB=cutlass.select_((Y&0xA0)==0xA0,Int32(1),Int32(0))
   ah=cutlass.select_(aB!=0,Y&0x1F,(Y&0x3F)*_b+N)
   bH=ah+cutlass.select_((Y&0x40)!=0,ah+0x20000,Int32(0))
   aR=_A(aC+(Z%_e)*16)
   e,r0,V=aR[1],aR[2],aR[3]
   hf=cutlass.select_((Y&0xB0)==0xB0,Int32(1),Int32(0))
   if hf!=0:
    _tN(am,ag,al,Q,rb,O,e,r0,V,ah&0x0F,(Y>>6)&1,mGs2,mY,PX,N,a6,aU)
   elif V<=8:
    _tO(am,ag,al,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,PX,aB,N,a6,aU,F.sq.data_ptr().toint(),F.cvbar.data_ptr().toint(),F.sfbar.data_ptr().toint())
   elif V<=16:
    _cK(am,_bd(16),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,16,True,PX,az)
   elif V<=32:
    _cK(am,_bd(32),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,32,True,PX,az)
   elif V<=48:
    _cK(am,_bd(48),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,48,True,PX,az)
   elif V<=64:
    _cK(am,_bd(64),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,64,True,PX,az)
   elif V<=96:
    _cK(am,_bd(96),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,96,True,PX,az)
   else:
    _cK(am,_bd(128),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,128,True,PX,az)
   ag=ag+cutlass.select_(V<=8,Int32(_bs//2)>>aB,Int32(_bs))
   if V<=8:
    cute.arch.fence_proxy("async.global")
    cute.arch.barrier(barrier_id=1,number_of_threads=256)
    if(aM==128)&((aB==0)|(N==0)):
     if not g2:
      _a_(aw+Int64(_c9+q)*4,Int32(2))
     else:
      _a_(aw+Int64(_c9+max_chunks+r0//128)*4,Int32(2)>>hf)
   else:
    if aM==128:
     _dU(F.edsc.data_ptr().toint(),r0,V,bH+cutlass.select_(g2,Int32(0x10000),Int32(0)),cutlass.select_(g2,max_chunks+r0//128,q))
    cute.arch.barrier_arrive(barrier_id=_hW,number_of_threads=_bV)
   aU=aU+aB
   Z=Z+1
   Y=_cf(aE+(Z%_e)*8,aC+(Z%_e)*16,(Z//_e)%2)
  cute.arch.barrier(barrier_id=_eA,number_of_threads=_bV)
  if aM==128:
   _dU(F.edsc.data_ptr().toint(),Int32(0),Int32(-1),Int32(0),Int32(-1))
  cute.arch.barrier_arrive(barrier_id=_hW,number_of_threads=_bV)
@cute.jit
def _cK(pipe,tiled_mma:cute.TiledMma,sB:cute.Tensor,sBw:cute.Tensor,kcount:Int32,sW_base:Int32,rb:Int32,lane:Int32,g2,e:Int32,r0:Int32,nrows:Int32,tile:Int32,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,NV:cutlass.Constexpr,PF:cutlass.Constexpr,PX:cutlass.Constexpr,EBOX:cutlass.Constexpr):
 ba=const_expr(NV>_aS)
 T2=const_expr(NV<=BK)
 wg=rb//4
 g=lane//4
 t4=lane%4
 Y=(t4&1)*514+16704
 V=(t4>>1)*4
 ap=tiled_mma.get_slice(wg*128)
 a8=cute.local_tile(sB,(NV,_ar,PX),(0,0,0))
 al=tiled_mma.make_fragment_B(ap.partition_B(a8))
 aC=ap.partition_shape_A((_fc,_ar))
 ag=[tiled_mma.make_fragment_A(aC),tiled_mma.make_fragment_A(aC)]
 aw=[cute.recast_tensor(ag[0],Uint32),cute.recast_tensor(ag[1],Uint32)]
 N=cute.make_rmem_tensor(ap.partition_shape_C((_fc,NV)),Float32)
 N.fill(0.0)
 tiled_mma.set(warpgroup.Field.ACCUMULATE,True)
 ak=pipeline.PipelineState(PX,kcount,kcount%PX,(kcount//PX)%2)
 aO=pipeline.PipelineState(PX,kcount,kcount%PX,(kcount//PX)%2)
 Q=Int32(16)
 if const_expr(T2):
  Z=cute.make_rmem_tensor(ap.partition_shape_C((_fc,NV)),Float32)
  Z.fill(0.0)
  an=sW_base-PX*(_aS*_ar*2)
  ph=(kcount//PX)%2
  gb=Int32(0)
  pipe.consumer_wait(pipeline.PipelineState(PX,kcount,0,ph))
  w=_A(sW_base+rb*_ak+lane*16)
  sv=_aW(Y,V,Q,sW_base+_y+rb*_af+g*8)
  x=_A(an+_fE+rb*_ak+lane*16)
  xv=_aW(Y,V,Q,an+_fE+_y+rb*_af+g*8)
  for kg in cutlass.range(_bs//2-1,unroll=1):
   aK=(gb+2)&7
   aM=ph^((gb+2)>>3)
   for j in cutlass.range_constexpr(2):
    for F in cutlass.range_constexpr(4):
     O=_ce(w[F],sv[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[0][r+4*F]=Uint32(O[r])
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[0][(None,None,F)],al[(None,None,F,gb+j)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if const_expr(j==1):
     pipe.consumer_release(pipeline.PipelineState(PX,kcount,gb,ph))
    if const_expr(j==0):
     if kg>0:
      pipe.consumer_release(pipeline.PipelineState(PX,kcount,(gb+7)&7,ph))
    for F in cutlass.range_constexpr(4):
     O=_ce(x[F],xv[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[1][r+4*F]=Uint32(O[r])
    ax=pipeline.PipelineState(PX,kcount,gb+1,ph)
    if const_expr(j==1):
     ax=pipeline.PipelineState(PX,kcount,aK,aM)
    pipe.consumer_wait(ax)
    st=sW_base+ax.index*(_y+_S)
    xt=an+ax.index*(_aS*_ar*2)+_fE
    w=_A(st+rb*_ak+lane*16)
    sv=_aW(Y,V,Q,st+_y+rb*_af+g*8)
    x=_A(xt+rb*_ak+lane*16)
    xv=_aW(Y,V,Q,xt+_y+rb*_af+g*8)
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,Z,ag[1][(None,None,F)],al[(None,None,F,gb+j)],Z)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
   gb=aK
   ph=aM
  for j in cutlass.range_constexpr(2):
   for F in cutlass.range_constexpr(4):
    O=_ce(w[F],sv[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[0][r+4*F]=Uint32(O[r])
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[0][(None,None,F)],al[(None,None,F,6+j)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(pipeline.PipelineState(PX,kcount,5+j,ph))
   for F in cutlass.range_constexpr(4):
    O=_ce(x[F],xv[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[1][r+4*F]=Uint32(O[r])
   if const_expr(j<1):
    pipe.consumer_wait(pipeline.PipelineState(PX,kcount,7,ph))
    st=sW_base+7*(_y+_S)
    xt=an+7*(_aS*_ar*2)+_fE
    w=_A(st+rb*_ak+lane*16)
    sv=_aW(Y,V,Q,st+_y+rb*_af+g*8)
    x=_A(xt+rb*_ak+lane*16)
    xv=_aW(Y,V,Q,xt+_y+rb*_af+g*8)
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,Z,ag[1][(None,None,F)],al[(None,None,F,6+j)],Z)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
  warpgroup.wait_group(0)
  pipe.consumer_release(pipeline.PipelineState(PX,kcount,7,ph))
 elif const_expr(PF and not ba and NV<=96 and PX==8):
  ph=(kcount//PX)%2
  gb=Int32(0)
  pipe.consumer_wait(pipeline.PipelineState(PX,kcount,0,ph))
  w=_A(sW_base+rb*_ak+lane*16)
  sv=_aW(Y,V,Q,sW_base+_y+rb*_af+g*8)
  w0,w1,w2,w3=w[0],w[1],w[2],w[3]
  s0,s1=sv[0],sv[1]
  for kg in cutlass.range(_bs//2-1,unroll=1):
   aK=(gb+2)&7
   aM=ph^((gb+2)>>3)
   for j in cutlass.range_constexpr(2):
    aA,az=(w0,w1,w2,w3),(s0,s1)
    for F in cutlass.range_constexpr(4):
     O=_ce(aA[F],az[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[j%2][r+4*F]=Uint32(O[r])
    ax=pipeline.PipelineState(PX,kcount,gb+(j+1),ph)
    if const_expr(j==1):
     ax=pipeline.PipelineState(PX,kcount,aK,aM)
    pipe.consumer_wait(ax)
    st=sW_base+ax.index*(_y+_S)
    w=_A(st+rb*_ak+lane*16)
    sv=_aW(Y,V,Q,st+_y+rb*_af+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[j%2][(None,None,F)],al[(None,None,F,gb+j)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if const_expr(j>0):
     pipe.consumer_release(pipeline.PipelineState(PX,kcount,gb+(j-1),ph))
    if const_expr(j==0):
     if kg>0:
      pipe.consumer_release(pipeline.PipelineState(PX,kcount,(gb+7)&7,ph))
   gb=aK
   ph=aM
  for j in cutlass.range_constexpr(2):
   aA,az=(w0,w1,w2,w3),(s0,s1)
   for F in cutlass.range_constexpr(4):
    O=_ce(aA[F],az[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[j%2][r+4*F]=Uint32(O[r])
   if const_expr(j<1):
    pipe.consumer_wait(pipeline.PipelineState(PX,kcount,7+j,ph))
    st=sW_base+(7+j)*(_y+_S)
    w=_A(st+rb*_ak+lane*16)
    sv=_aW(Y,V,Q,st+_y+rb*_af+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[j%2][(None,None,F)],al[(None,None,F,6+j)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(pipeline.PipelineState(PX,kcount,5+j,ph))
  warpgroup.wait_group(0)
  pipe.consumer_release(pipeline.PipelineState(PX,kcount,7,ph))
 else:
  pipe.consumer_wait(ak)
  sb=ak.index
  st=sW_base+sb*(_y+_S)
  w=_A(st+rb*_ak+lane*16)
  sv=_aW(Y,V,Q,st+_y+rb*_af+g*8)
  w0,w1,w2,w3=w[0],w[1],w[2],w[3]
  s0,s1=sv[0],sv[1]
  for bd in cutlass.range(_bs//2-1,unroll=1):
   for h in cutlass.range_constexpr(2):
    aA,az=(w0,w1,w2,w3),(s0,s1)
    for F in cutlass.range_constexpr(4):
     O=_ce(aA[F],az[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[h][r+4*F]=Uint32(O[r])
    aW=sb
    ak.advance()
    pipe.consumer_wait(ak)
    sb=ak.index
    st=sW_base+sb*(_y+_S)
    w=_A(st+rb*_ak+lane*16)
    sv=_aW(Y,V,Q,st+_y+rb*_af+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[h][(None,None,F)],al[(None,None,F,aW)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if bd>0 or h==1:
     pipe.consumer_release(aO)
     aO.advance()
  for h in cutlass.range_constexpr(2):
   aA,az=(w0,w1,w2,w3),(s0,s1)
   for F in cutlass.range_constexpr(4):
    O=_ce(aA[F],az[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[h][r+4*F]=Uint32(O[r])
   aW=sb
   if const_expr(h==0):
    ak.advance()
    pipe.consumer_wait(ak)
    sb=ak.index
    st=sW_base+sb*(_y+_S)
    w=_A(st+rb*_ak+lane*16)
    sv=_aW(Y,V,Q,st+_y+rb*_af+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[h][(None,None,F)],al[(None,None,F,aW)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(aO)
   aO.advance()
  warpgroup.wait_group(0)
  pipe.consumer_release(aO)
 a5=sW_base+(PX*(_y+_S)+1023)//1024*1024
 a4=g%2
 bh=cutlass.select_(a4==1,Int32(0x3276),Int32(0x5410))
 w=2*t4+a4
 if g2:
  gs=mGs2[e]
  JS=const_expr(min(NV//8,EBOX//2))
  ps=[]
  for j in cutlass.range_constexpr(JS):
   for hh in cutlass.range_constexpr(2):
    ps.append(_ah(N[4*j+2*hh]*gs,N[4*j+2*hh+1]*gs))
  ws=[]
  for j in cutlass.range_constexpr(JS,NV//8):
   for hh in cutlass.range_constexpr(2):
    p=_ah(N[4*j+2*hh]*gs,N[4*j+2*hh+1]*gs)
    q=cute.arch.shuffle_sync_bfly(p,4)
    ws.append(_dT(p,q,bh))
  mi=lane//8
  ri=lane%8
  so=a5+(rb//4)*1024+(mi//2)*2048+ri*128+(((rb%4)*2+mi%2)^ri)*16
  aN=[]
  if const_expr(T2):
   for j in cutlass.range_constexpr(JS):
    for hh in cutlass.range_constexpr(2):
     aN.append(_ah(Z[4*j+2*hh]*gs,Z[4*j+2*hh+1]*gs))
  cute.arch.barrier(barrier_id=_eA,number_of_threads=_bV)
  for j in cutlass.range_constexpr(0,JS-1,2):
   _eH(so+j*2048,ps[2*j],ps[2*j+1],ps[2*j+2],ps[2*j+3])
  if const_expr(T2):
   for j in cutlass.range_constexpr(0,JS-1,2):
    _eH(so+_g0*1024+j*2048,aN[2*j],aN[2*j+1],aN[2*j+2],aN[2*j+3])
  _eR()
 else:
  gs=mGs13[e]
  ws=[]
  for j in cutlass.range_constexpr(NV//8):
   ws.append(_ah(_aG(N[4*j]*gs,N[4*j+2]*gs),_aG(N[4*j+1]*gs,N[4*j+3]*gs)))
  mi=lane//8
  ri=lane%8
  so=a5+mi*1024+ri*128+(rb^ri)*16
  aB=[]
  if const_expr(T2):
   for j in cutlass.range_constexpr(NV//8):
    aB.append(_ah(_aG(Z[4*j]*gs,Z[4*j+2]*gs),_aG(Z[4*j+1]*gs,Z[4*j+3]*gs)))
  cute.arch.barrier(barrier_id=_eA,number_of_threads=_bV)
  for j in cutlass.range_constexpr(0,NV//8-3,4):
   _eH(so+j*1024,ws[j],ws[j+1],ws[j+2],ws[j+3])
  if const_expr(NV//8%4==2):
   _kY(so+(NV//8-2)*1024,ws[NV//8-2],ws[NV//8-1])
  if const_expr(T2):
   for j in cutlass.range_constexpr(0,NV//8-3,4):
    _eH(so+(_g0+j)*1024,aB[j],aB[j+1],aB[j+2],aB[j+3])
   if const_expr(NV//8%4==2):
    _kY(so+(_g0+NV//8-2)*1024,aB[NV//8-2],aB[NV//8-1])
  _eR()
@cute.jit
def _tN(pipe,kcount:Int32,sB_base:Int32,sW_base:Int32,rb:Int32,lane:Int32,e:Int32,r0:Int32,nrows:Int32,tile:Int32,hidx:Int32,mGs2:cute.Tensor,mY:cute.Tensor,PX:cutlass.Constexpr,rank:Int32,kbar:Int32,nks:Int32):
 lane=_oh()
 g=lane//4
 Z=lane%4
 al=(Z&1)*514+16704
 ak=(Z>>1)*4
 xo=(lane%8)*_gr+(lane//8)*16
 F=cute.make_rmem_tensor((8,),Float32)
 F.fill(0.0)
 ph=(kcount//PX)%2
 Y=Int32(0)
 ag=_dg()
 ax=ag*264+4
 for kg in cutlass.range(Int32(_bs//8),unroll=1):
  for j in cutlass.range_constexpr(2):
   ah=pipeline.PipelineState(PX,kcount,Y+j,ph)
   pipe.consumer_wait(ah)
   si=Y+j
   xs=sB_base+si*(_aS*_ar*2)
   wl=[]
   aj=[]
   for hb in cutlass.range_constexpr(2):
    st=sW_base+si*(_y+_S)
    if const_expr(hb>0):
     st=xs+_hX
    wl.append(_A(st+rb*_ak+lane*16))
    aj.append(_aW(al,ak,ag,st+_y+rb*_af+g*8))
   ae=[]
   for V in cutlass.range_constexpr(2):
    xb=xs+xo+V*(_ar*2)
    ae.append([_cW(xb),_cW(xb+64)])
   pipe.consumer_release(ah)
   for V in cutlass.range_constexpr(2):
    for O in cutlass.range_constexpr(4):
     b=ae[V][O//2]
     a=_ib(wl[V][O],aj[V][O//2],ax)
     ao=const_expr(4*(O%2))
     d=_c8(a,b[2*(O%2)],b[2*(O%2)+1],[F[ao+i]for i in range(4)])
     for i in cutlass.range_constexpr(4):
      F[ao+i]=d[i]
  ph=ph^((Y+2)>>3)
  Y=(Y+2)&7
 ka=sW_base+(PX*(_y+_S)+1023)//1024*1024+_lj+(rb*32+lane)*32
 if rank!=0:
  _jR(ka,kbar,[F[i]+F[4+i]for i in range(4)]+[Float32(0.0)for i in range(4)])
 else:
  if(rb==0)&(lane==0):
   _ac(kbar,Int32(256*32))
  _jS(kbar,nks%2)
  v=_A(ka)
  for i in cutlass.range_constexpr(4):
   F[i]=F[i]+_bu(v[i])
 N=g%2
 ay=cutlass.select_(N==1,Int32(0x3276),Int32(0x5410))
 gs=mGs2[e]
 pq=[]
 for I in cutlass.range_constexpr(2):
  p=_ah((F[2*I]+F[4+2*I])*gs,(F[2*I+1]+F[4+2*I+1])*gs)
  pq.append((p,cute.arch.shuffle_sync_bfly(p,4)))
 if(2*Z+N<nrows)&(rank==0):
  h0=((2*tile+hidx)*_bL+rb)*16+g
  ya=_g(mY)+(Int64(r0+2*Z+N)*_o+h0-N)*2
  for I in cutlass.range_constexpr(2):
   _aU(ya+Int64(8*I)*2,_dT(pq[I][0],pq[I][1],ay))
@cute.jit
def _tP(sW_base:Int32,sB_base:Int32,sq:Int32,cvbar:Int32,sfbar:Int32,fbar:Int32,ibar:Int32,uinf:Int32,h:Int32,PX:cutlass.Constexpr):
 Q=_dg()
 F=Int32(0)
 I=Int32(0)
 so=(h>>3)*_af+(h&7)*8
 O=_cf(ibar+(I%_e)*8,uinf+(I%_e)*16,(I//_e)%2)
 while O>=0:
  Y=cutlass.select_((O&0xA0)==0xA0,Int32(1),Int32(0))
  ae=_A(uinf+(I%_e)*16)
  V=ae[3]
  if(V<=8)&((O&0xB0)!=0xB0):
   for i in cutlass.range(Int32(_bs//2)>>Y,unroll=1):
    si=(F+i)&(PX-1)
    _eT(fbar+si*8,((F+i)//PX)&1)
    N=i&3
    _eT(sfbar+N*8,((i>>2)+1)&1)
    xs=sB_base+si*(_aS*_ar*2)
    for Z in cutlass.range_constexpr(4):
     st=sW_base+si*(_y+_S)
     if const_expr(Z>0):
      st=xs+_hX+(Z-1)*(_y+_S)
     r=_dp(st+_y+so)
     _dU(sq+N*4096+Z*1024+h*16,_dj(r[0],Q,False),_dj(r[0],Q,True),_dj(r[1],Q,False),_dj(r[1],Q,True))
    _fQ(cvbar+N*8,Int32(1))
  F=F+cutlass.select_(V<=8,Int32(_bs//2)>>Y,Int32(_bs))
  I=I+1
  O=_cf(ibar+(I%_e)*8,uinf+(I%_e)*16,(I//_e)%2)
@cute.jit
def _tO(pipe,kcount:Int32,sB_base:Int32,sW_base:Int32,rb:Int32,lane:Int32,g2,e:Int32,r0:Int32,nrows:Int32,tile:Int32,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,PX:cutlass.Constexpr,ksp:Int32,rank:Int32,kbar:Int32,nks:Int32,sq:Int32,cvbar:Int32,sfbar:Int32):
 lane=_oh()
 g=lane//4
 t4=lane%4
 xo=(lane%8)*_gr+(lane//8)*16
 F=cute.make_rmem_tensor((16,),Float32)
 F.fill(0.0)
 ph=(kcount//PX)%2
 gb=Int32(0)
 az=_dg()
 ay=az*264+4
 for kg in cutlass.range(Int32(_bs//4)>>ksp,unroll=1):
  for j in cutlass.range_constexpr(2):
   aD=pipeline.PipelineState(PX,kcount,gb+j,ph)
   _eT(cvbar+(((kg&1)<<1)+j)*8,(kg>>1)&1)
   si=gb+j
   xs=sB_base+si*(_aS*_ar*2)
   wl=[]
   an=[]
   for hb in cutlass.range_constexpr(4):
    st=sW_base+si*(_y+_S)
    if const_expr(hb>0):
     st=xs+_hX+(hb-1)*(_y+_S)
    wl.append(_A(st+rb*_ak+lane*16))
    an.append([_B(sq+(((kg&1)<<1)+j)*4096+hb*1024+rb*128+g*16+t4*4)]*4)
   al=[]
   for bb in cutlass.range_constexpr(2):
    xb=xs+xo+bb*(_ar*2)
    al.append([_cW(xb),_cW(xb+64)])
   pipe.consumer_release(aD)
   _fQ(sfbar+(((kg&1)<<1)+j)*8,cutlass.select_(lane==0,Int32(1),Int32(0)))
   for bb in cutlass.range_constexpr(2):
    for ks in cutlass.range_constexpr(4):
     for h in cutlass.range_constexpr(2):
      w=wl[2*h+bb]
      sv=an[2*h+bb]
      b=al[bb][ks//2]
      a=_ib(w[ks],sv[ks],ay)
      ao=const_expr(8*h+4*(ks%2))
      d=_c8(a,b[2*(ks%2)],b[2*(ks%2)+1],[F[ao+i]for i in range(4)])
      for i in cutlass.range_constexpr(4):
       F[ao+i]=d[i]
  ph=ph^((gb+2)>>3)
  gb=(gb+2)&7
 if ksp!=0:
  ka=sW_base+(PX*(_y+_S)+1023)//1024*1024+_lj+(rb*32+lane)*32
  if rank!=0:
   _jR(ka,kbar,[F[8*h+i]+F[8*h+4+i]for h in range(2)for i in range(4)])
  else:
   if(rb==0)&(lane==0):
    _ac(kbar,Int32(256*32))
   _jS(kbar,nks%2)
   for h in cutlass.range_constexpr(2):
    v=_A(ka+16*h)
    for i in cutlass.range_constexpr(4):
     F[8*h+i]=F[8*h+i]+_bu(v[i])
 N=g%2
 am=cutlass.select_(N==1,Int32(0x3276),Int32(0x5410))
 if g2:
  Q=mGs2[e]
  V=[]
  for h in cutlass.range_constexpr(2):
   for O in cutlass.range_constexpr(2):
    p=_ah((F[8*h+2*O]+F[8*h+4+2*O])*Q,(F[8*h+2*O+1]+F[8*h+4+2*O+1])*Q)
    V.append((p,cute.arch.shuffle_sync_bfly(p,4)))
  if(2*t4+N<nrows)&((ksp==0)|(rank==0)):
   for h in cutlass.range_constexpr(2):
    h0=((2*tile+h)*_bL+rb)*16+g
    ya=_g(mY)+(Int64(r0+2*t4+N)*_o+h0-N)*2
    for O in cutlass.range_constexpr(2):
     _aU(ya+Int64(8*O)*2,_dT(V[2*h+O][0],V[2*h+O][1],am))
 else:
  Q=mGs13[e]
  V=[]
  for h in cutlass.range_constexpr(2):
   Y=[F[8*h+i]+F[8*h+4+i]for i in range(4)]
   p=_ah(_aG(Y[0]*Q,Y[2]*Q),_aG(Y[1]*Q,Y[3]*Q))
   V.append((p,cute.arch.shuffle_sync_bfly(p,4)))
  if(2*t4+N<nrows)&((ksp==0)|(rank==0)):
   for h in cutlass.range_constexpr(2):
    f=((2*tile+h)*_bL+rb)*8+g
    ia=_g(mInter)+(Int64(r0+2*t4+N)*_o+f-N)*2
    _aU(ia,_dT(V[h][0],V[h][1],am))
@cute.jit
def _un(mXg:cute.Tensor,mInter:cute.Tensor,mW13q:cute.Tensor,mW13s:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,max_chunks:Int32,n_clusters:Int32,stream,widths:cutlass.Constexpr):
 PX,ak=_eB(widths)
 I=cutlass.tensor_utils.LayoutEnum.from_tensor(mXg)
 sB_layout_staged=sm90_utils.make_smem_layout_b(I,(_fc,_aS,_ar),BFloat16,PX)
 F=sm90_utils.make_smem_layout_b(I,(_fc,_uk,_ar),BFloat16,PX//2)
 N=cute.slice_(sB_layout_staged,(None,None,0))
 op=cpasync.CopyBulkTensorTileG2SMulticastOp()
 ag,aq=cpasync.make_tiled_tma_atom(op,mXg,N,(_aS,_ar),num_multicast=_b)
 Z,an=cpasync.make_tiled_tma_atom(op,mInter,N,(_aS,_ar),num_multicast=_b)
 Y=cute.slice_(sm90_utils.make_smem_layout_b(I,(_fc,BK,_ar),BFloat16,1),(None,None,0))
 V,am=cpasync.make_tiled_tma_atom(op,mXg,Y,(BK,_ar),num_multicast=_b)
 Q,al=cpasync.make_tiled_tma_atom(op,mInter,Y,(BK,_ar),num_multicast=_b)
 sE_layout=sm90_utils.make_smem_layout_epi(BFloat16,cutlass.tensor_utils.LayoutEnum.from_tensor(mY),(8,64),ak)
 O=cute.slice_(sE_layout,(None,None,0))
 ah,au=cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(),mY,O,(8,64))
 ae,ap=cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(),mInter,O,(8,64))
 @cute.struct
 class Storage:
  mbar:cute.struct.MemRange[cutlass.Int64,PX*2]
  edsc:cute.struct.MemRange[Int32,4]
  ubar:cute.struct.MemRange[cutlass.Int64,_e]
  ucu:cute.struct.MemRange[Int32,_e]
  ibar:cute.struct.MemRange[cutlass.Int64,_e]
  uinf:cute.struct.MemRange[Int32,4*_e]
  kbar:cute.struct.MemRange[cutlass.Int64,1]
  cvbar:cute.struct.MemRange[cutlass.Int64,4]
  sfbar:cute.struct.MemRange[cutlass.Int64,4]
  sB:cute.struct.Align[cute.struct.MemRange[BFloat16,cute.cosize(sB_layout_staged)],1024]
  sW:cute.struct.Align[cute.struct.MemRange[Uint8,PX*(_y+_S)],128]
  sE:cute.struct.Align[cute.struct.MemRange[BFloat16,cute.cosize(sE_layout)],1024]
  sq:cute.struct.Align[cute.struct.MemRange[Int32,4*1024],1024]
 _um(ag,aq,Z,an,V,am,Q,al,mXg,mW13q,mW13s,mW2q,mW2s,mGs13,mGs2,mInter,mY,mMeta,mChunks,max_chunks,sB_layout_staged,F,ah,au,ae,ap,sE_layout,Storage,widths).launch(grid=(n_clusters*_b,1,1),block=(_a0,1,1),cluster=(_b,1,1),stream=stream,use_pdl=True)
@cute.kernel
def _sV(mY:cute.Tensor,mPair:cute.Tensor,mW:cute.Tensor,mNw:cute.Tensor,mOut:cute.Tensor,eps:Float32,mMeta:cute.Tensor,max_chunks:Int32):
 _H()
 cute.arch.griddepcontrol_launch_dependents()
 aO,_,_=cute.arch.thread_idx()
 al,_,_=cute.arch.block_idx()
 ae,_,_=cute.arch.grid_dim()
 aF=cute.arch.make_warp_uniform(cute.arch.warp_idx())
 ag=cute.arch.lane_idx()
 bd=cutlass.utils.SmemAllocator()
 bi=bd.allocate_tensor(Int64,cute.make_layout((_kt+_a*_a*4)//8),byte_alignment=128)
 N=bi.iterator.toint()
 ay=N+_pz
 aw=N+_oO
 aD=N+_pA
 aR=N+_qG
 a8=N+_pB
 aX=N+_kt
 aW=Int64(mY.shape[0]//3)
 if aO==0:
  for k in cutlass.range_constexpr(_a):
   _L(ay+k*8,Int32(1))
   _L(aw+k*8,Int32(_e))
  cute.arch.mbarrier_init_fence()
 cute.arch.barrier()
 am=(mOut.shape[0]-al+ae-1)//ae
 if aF==_l4:
  aA=ag//_a
  sl=ag%_a
  aN=_g(mPair)
  aZ=_g(mW)
  y=_g(mY)+aW*(2*_o*2)
  aT=_g(mMeta)+Int64(_c9+max_chunks)*4
  aG=Int32(-1)
  aH=Float32(0.0)
  if aA<am:
   i0=Int64(al+aA*ae)*_a+sl
   aG=_bP(aN+i0*4)
   aH=_i1(aZ+i0*4)
  Z=Int32(0)
  ax=Int32(0)
  aj=Int32(0)
  for aU in cutlass.range((am+3)//4,unroll=1):
   aq=aG
   bA=aH
   aG=Int32(-1)
   aH=Float32(0.0)
   jn=4*aU+4+aA
   if jn<am:
    i1=Int64(al+jn*ae)*_a+sl
    aG=_bP(aN+i1*4)
    aH=_i1(aZ+i1*4)
   bh=cute.arch.vote_ballot_sync(aq>=0)
   for g in cutlass.range_constexpr(4):
    jj=4*aU+g
    if jj<am:
     aM=(bh>>(8*g))&0xFF
     n=cute.arch.popc(aM)
     st=jj%_a
     while(jj-aj>=_a)|(Z+n-ax>_V):
      _h(aw+(aj%_a)*8,(aj//_a)%2)
      ax=ax+(_B(aD+(aj%_a)*4)&0xFF)
      aj=aj+1
     aL=cute.arch.popc(aM&((Int32(1)<<sl)-1))
     if aA==g:
      if aq>=0:
       _ax(aR+(st*_a+aL)*4,bA)
       _x(aX+(st*_a+aL)*4,aq)
     cute.arch.sync_warp()
     if ag==0:
      _x(aD+st*4,n|((Z%_V)<<8))
      _ac(ay+st*8,n*(_o*2))
     cute.arch.sync_warp()
     if aA==g:
      if aq>=0:
       while _ez(aT+Int64(aq//128)*4)<_o//128:
        _bK(Int32(256))
       cute.arch.fence_proxy("async.global")
       _a3(N+((Z+aL)%_V)*(_o*2),y+Int64(aq)*(_o*2),Int32(_o*2),ay+st*8)
     Z=Z+n
 else:
  gi=aF//_e
  wi=aF%_e
  gt=aO%(_e*32)
  aK=[(c*_e*32+gt)*8 for c in range(_dy)]
  w=[mNw[aK[c]+k]for c in range(_dy)for k in range(8)]
  bz=_g(mOut)
  bC=_g(mY)
  F=cute.make_rmem_tensor((8*_dy,),Float32)
  for jj in cutlass.range(gi,am,_b,unroll=1):
   t=al+jj*ae
   st=jj%_a
   _h(ay+st*8,(jj//_a)%2)
   aV=_B(aD+st*4)
   n=aV&0xFF
   au=aV>>8
   for i in cutlass.range(n,unroll=1):
    rr=Int64(_B(aX+(st*_a+i)*4))
    for h in cutlass.range_constexpr(-(-3*_o*2//128//(_e*32))):
     ln=gt+_e*32*h
     if ln<3*_o*2//128:
      _AA(bC+(Int64(ln//(_o*2//128))*aW+rr)*(_o*2)+(ln%(_o*2//128))*128)
   pb=a8+(gi*2+(jj//_b)%2)*(_a*_e*4)
   for i2 in cutlass.range(n//2,unroll=1):
    i=2*i2
    V=[]
    for j in cutlass.range_constexpr(2):
     I=au+i+j
     V.append(N+cutlass.select_(I>=_V,I-_V,I)*(_o*2)+gt*16)
    ps=[Float32(0.0)for _ in range(2)]
    for c in cutlass.range_constexpr(_dy):
     qs=[_A(V[j]+c*_e*512)for j in range(2)]
     for k in cutlass.range_constexpr(4):
      for j in cutlass.range_constexpr(2):
       lo,hi=_bA(qs[j][k])
       u0=lo*w[8*c+2*k]
       u1=hi*w[8*c+2*k+1]
       ps[j]=ps[j]+u0*u0+u1*u1
    for o in(16,8,4,2,1):
     for j in cutlass.range_constexpr(2):
      ps[j]=ps[j]+cute.arch.shuffle_sync_bfly(ps[j],offset=o)
    if ag==0:
     for j in cutlass.range_constexpr(2):
      _ax(pb+((i+j)*_e+wi)*4,ps[j])
   if n%2==1:
    i=n-1
    V=[]
    for j in cutlass.range_constexpr(1):
     I=au+i+j
     V.append(N+cutlass.select_(I>=_V,I-_V,I)*(_o*2)+gt*16)
    ps=[Float32(0.0)for _ in range(1)]
    for c in cutlass.range_constexpr(_dy):
     qs=[_A(V[j]+c*_e*512)for j in range(1)]
     for k in cutlass.range_constexpr(4):
      for j in cutlass.range_constexpr(1):
       lo,hi=_bA(qs[j][k])
       u0=lo*w[8*c+2*k]
       u1=hi*w[8*c+2*k+1]
       ps[j]=ps[j]+u0*u0+u1*u1
    for o in(16,8,4,2,1):
     for j in cutlass.range_constexpr(1):
      ps[j]=ps[j]+cute.arch.shuffle_sync_bfly(ps[j],offset=o)
    if ag==0:
     for j in cutlass.range_constexpr(1):
      _ax(pb+((i+j)*_e+wi)*4,ps[j])
   cute.arch.barrier(barrier_id=1+gi,number_of_threads=_e*32)
   F.fill(0.0)
   for i2 in cutlass.range(n//2,unroll=1):
    i=2*i2
    an=[]
    V=[]
    for j in cutlass.range_constexpr(2):
     ap=Float32(0.0)
     for k in cutlass.range_constexpr(_e):
      ap=ap+_bu(_B(pb+((i+j)*_e+k)*4))
     an.append(_bu(_B(aR+(st*_a+i+j)*4))*_fa(ap*Float32(1.0/_o)+eps))
     I=au+i+j
     V.append(N+cutlass.select_(I>=_V,I-_V,I)*(_o*2)+gt*16)
    for j in cutlass.range_constexpr(2):
     for c in cutlass.range_constexpr(_dy):
      q=_A(V[j]+c*_e*512)
      for k in cutlass.range_constexpr(4):
       lo,hi=_bA(q[k])
       F[8*c+2*k]=F[8*c+2*k]+lo*w[8*c+2*k]*an[j]
       F[8*c+2*k+1]=F[8*c+2*k+1]+hi*w[8*c+2*k+1]*an[j]
   if n%2==1:
    i=n-1
    an=[]
    V=[]
    for j in cutlass.range_constexpr(1):
     ap=Float32(0.0)
     for k in cutlass.range_constexpr(_e):
      ap=ap+_bu(_B(pb+((i+j)*_e+k)*4))
     an.append(_bu(_B(aR+(st*_a+i+j)*4))*_fa(ap*Float32(1.0/_o)+eps))
     I=au+i+j
     V.append(N+cutlass.select_(I>=_V,I-_V,I)*(_o*2)+gt*16)
    for j in cutlass.range_constexpr(1):
     for c in cutlass.range_constexpr(_dy):
      q=_A(V[j]+c*_e*512)
      for k in cutlass.range_constexpr(4):
       lo,hi=_bA(q[k])
       F[8*c+2*k]=F[8*c+2*k]+lo*w[8*c+2*k]*an[j]
       F[8*c+2*k+1]=F[8*c+2*k+1]+hi*w[8*c+2*k+1]*an[j]
   cute.arch.sync_warp()
   if ag==0:
    _J(aw+st*8)
   for c in cutlass.range_constexpr(_dy):
    _fb(bz+(Int64(t)*_o+aK[c])*2,_ah(F[8*c],F[8*c+1]),_ah(F[8*c+2],F[8*c+3]),_ah(F[8*c+4],F[8*c+5]),_ah(F[8*c+6],F[8*c+7]))
 if al==ae-1:
  cute.arch.griddepcontrol_wait()
@cute.jit
def _sW(mY:cute.Tensor,mPair:cute.Tensor,mW:cute.Tensor,mNw:cute.Tensor,mOut:cute.Tensor,eps:Float32,mMeta:cute.Tensor,max_chunks:Int32,n_ctas:Int32,stream):
 _sV(mY,mPair,mW,mNw,mOut,eps,mMeta,max_chunks).launch(grid=(n_ctas,1,1),block=((_l4+1)*32,1,1),stream=stream,use_pdl=True)
@dsl_user_op
def _kl(addr:Int64,ok:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.i32()]*4),[_i(addr,Int64),_i(ok,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, -1;\n\tmov.b32 $1, -1;\n\t""mov.b32 $2, -1;\n\tmov.b32 $3, -1;\n\t@p ld.global.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];\n\t}","=r,=r,=r,=r,l,r",side_effects=True)
 return _au(F,Int32,4)
def _py(kernel:str)->str:
 F=_uj.get(kernel)
 return f"--enable-tvm-ffi --ptxas-options '{F}'"if F else"--enable-tvm-ffi"
_uj={"mx_gemm128":"-O2 -regUsageLevel=6"}
_f0=66
def _v16_mx__compile_all():
 fake=cute.runtime.make_fake_tensor
 N=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
 n=cute.sym_int
 I=lambda:fake(Int32,(n(),),stride=(1,),assumed_align=4)
 Q=lambda:fake(Float32,(n(),),stride=(1,),assumed_align=4)
 O=lambda:fake(Uint8,(n(),),stride=(1,),assumed_align=16)
 F=lambda:fake(BFloat16,(n(),_o),stride=(_o,1),assumed_align=16)
 return{"gather":cute.compile(_tf,_nJ(_o),I(),I(),I(),I(),I(),F(),Int32(1),Int32(1),N,_aS,options=_py("mx_norm_gather")),"gemm":cute.compile(_un,F(),F(),O(),O(),O(),O(),fake(Float32,(_l,),stride=(1,),assumed_align=4),fake(Float32,(_l,),stride=(1,),assumed_align=4),F(),I(),I(),Int32(1),Int32(1),N,_qH,options=_py("mx_gemm128")),"combine":cute.compile(_sW,F(),I(),Q(),fake(Float32,(_o,),stride=(1,),assumed_align=16),F(),Float32(_ai),I(),Int32(1),Int32(1),N,options=_py("mx_combine")),}
def _sn(state:dict)->dict:
 return{"fns":_v16_mx__compile_all(),"kp":_oN(state),"ls":torch.zeros(1,dtype=torch.int32,device=state["mx"]["w13q"].device)}
def _yC(x,topk_ids,topk_weights,cs:dict,st:dict):
 m=x.shape[0]
 I=m*_a
 N=I+_l*_aS
 F=I//_aS+_l
 Q=x.device
 ae=torch.empty((I,),dtype=torch.int32,device=Q)
 V=torch.empty((_c9+2*F,),dtype=torch.int32,device=Q)
 O=torch.empty(((_e+4*(_dW+_gZ))*F,),dtype=torch.int32,device=Q)
 Y=torch.empty((3*N,_o),dtype=torch.bfloat16,device=Q)
 xg,ag,y=Y[:N],Y[N:2*N],Y[2*N:]
 ah=torch.empty((m,_o),dtype=torch.bfloat16,device=Q)
 Z=cs["fns"]
 Z["gather"](x,topk_ids.reshape(-1),cs["ls"],ae,V,O,xg,F,-(-m//_b))
 Z["gemm"](xg,ag,cs["kp"][0],cs["kp"][1],cs["kp"][2],st["w2s"],st["gs13"],st["gs2"],y,V,O,F,_f0)
 Z["combine"](Y,ae,topk_weights.reshape(-1),st["norm_w"],ah,_ai,V,F,_f0*_b*_b)
 return ah
def _v3(data:_e9,state:dict)->torch.Tensor:
 return _yC(data["hidden_states"],data["topk_ids"],data["topk_weights"],state["v16"],state["mx"])
_fe,_a1,_aT=128,128,64
_bD=_o//_aT
_cl=_fe//16
_as,_am=512,64
_C,_ag=_cl*_as,_cl*_am
_gK,_jY=2*_o//16,_o//16
_us=2*_a1
_qR,_BE=(16,32,48,64,96,128),(64,128,256)
_dZ,_g2=_gK//_cl//_b,_jY//_cl//_b
_ut=_gK//_cl
_sA,_sB,_ll,_c_=0,1,2,8
_qQ=32*1024
_lN=8*_gr
_fG=BK*_aT*2
_g3=BK//4
_h2,_eD,_bW=4,5,288
_l9=_b*_e
_dE=_o//(_e*256)
_pP,_oW,_pQ,_qP,_pR,_pS=98304,98368,98432,98464,98720,99232
@cute.jit
def _wL(dsc:Int32,atom_y:cute.CopyAtom,ys:cute.Tensor,yg:cute.Tensor,atom_i:cute.CopyAtom,is_:cute.Tensor,ig:cute.Tensor,meta:Int64,lane:Int32,EBOX:cutlass.Constexpr):
 cpasync.prefetch_descriptor(atom_y)
 cpasync.prefetch_descriptor(atom_i)
 cute.arch.barrier_arrive(barrier_id=_eD,number_of_threads=_bW)
 n=Int32(0)
 while n>=0:
  cute.arch.barrier(barrier_id=_h2,number_of_threads=_bW)
  r,n,F,q=_A(dsc)
  O=1+(F>>17)
  F=F&0x1FFFF
  if n>=0:
   for t in cutlass.range(O,unroll=1):
    if F>=0x10000:
     for k in cutlass.range(cutlass.min((n+7)//8,EBOX//2),unroll=1):
      for c in cutlass.range_constexpr(2):
       cute.copy(atom_y,ys[(None,t*_g3+2*k+c)],yg[(None,r//8+k,2*(F-0x10000+t)+c)])
    else:
     for k in cutlass.range((n+7)//8,unroll=1):
      cute.copy(atom_i,is_[(None,t*_g3+k)],ig[(None,r//8+k,F+t)])
   cute.arch.cp_async_bulk_commit_group()
   _fO()
   cute.arch.sync_warp()
   cute.arch.barrier_arrive(barrier_id=_eD,number_of_threads=_bW)
   if q>=0:
    _gq()
    cute.arch.fence_proxy("async.global")
    cute.arch.sync_warp()
    if lane==0:
     _a_(meta+Int64(_c_+q)*4,Int32(O))
     if(F>=0x10000)&(n>128):
      _a_(meta+Int64(_c_+q+1)*4,Int32(1))
 _gq()
@dsl_user_op
def _sZ(addr:Int64,*,loc=None,ip=None)->Int64:
 return Int64(_r(_MT.i64(),[_i(addr,Int64)],"ld.relaxed.gpu.global.u64 $0, [$1];","=l,l",side_effects=True))
@cute.jit
def _uw(ctr:Int64):
 cute.arch.inline_ptx("red.release.gpu.global.add.u64 [{$r0}], 1;",read_only_args=[ctr])
@dsl_user_op
def _v5(ctr:Int64,v0:Int64,n:Int32,*,loc=None,ip=None):
 F=""if _s==2 else("WAIT:\n\tld.acquire.gpu.global.u64 v, [$0];\n\tsetp.lt.u64 p, v, t;\n\t@p bra WAIT;\n\t")
 _r(None,[_i(ctr,Int64),_i(v0,Int64),_i(n,Int32)],"{\n\t.reg .pred p;\n\t.reg .b64 g, t, v;\n\tcvt.u64.u32 g, $2;\n\tdiv.u64 t, $1, g;\n\t""add.u64 t, t, 1;\n\tmul.lo.u64 t, t, g;\n\t"+F+"fence.proxy.async.global;\n\t}","l,l,r",side_effects=True)
@cute.jit
def _wM(ctr:Int64,bidx:Int32):
 if const_expr(_s!=0):
  h=(_bP(ctr)*Int32(7919)+bidx)*Int32(-1640531535)
  if((h>>28)&3)==0:
   for _ in cutlass.range((h>>18)&15,unroll=1):
    _bK(Int32(1000))
@cute.jit
def _ux(mX:cute.Tensor,mIds:cute.Tensor,mLs:cute.Tensor,tidx:Int32,warp:Int32,lane:Int32,bidx:Int32,gdim:Int32):
 F=mX.shape[0]
 T=(F+gdim-1)//gdim
 I=bidx*T
 N=warp>=(_a0-_w)//32
 Z=_ja()
 ah=cute.make_tiled_copy_tv(Z,cute.make_layout(_w),cute.make_layout(8)).get_slice((tidx+_w-(_a0-_w))%_w)
 xs=[]
 for r in cutlass.range_constexpr(_aq):
  ae=ah.partition_S(mX[cutlass.min(I+r,F-1),None])
  O=cute.make_rmem_tensor_like(ae)
  if N&(T>r)&(I+r<F):
   _pr(mX,I+r,(tidx+_w-(_a0-_w))%_w,O)
  xs.append(O)
 ls=_bP(_g(mLs))
 Q=_g(mIds)
 Y=I*_a+lane
 V=Int32(-1)
 if(warp==0)&(lane<T*_a)&(Y<mIds.shape[0]):
  V=_bP(Q+Int64(Y)*4)
 n4=mIds.shape[0]//4
 vs=[_kl(Q+Int64(tidx+gk*_a0)*16,cutlass.select_(tidx+gk*_a0<n4,Int32(1),Int32(0)))for gk in range(_b)]
 return xs,vs,V,ls
@cute.jit
def _z8(mX:cute.Tensor,mPair:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,mXg:cute.Tensor,max_chunks:Int32,hist:cute.Tensor,route_rows:cute.Tensor,sinf:Int32,gbar:Int64,tidx:Int32,warp:Int32,lane:Int32,bidx:Int32,gdim:Int32,xs,vs,own:Int32,ls:Int32,bw:cutlass.Constexpr):
 ah=mX.shape[0]
 T=(ah+gdim-1)//gdim
 aC=bidx*T
 am=warp>=(_a0-_w)//32
 al=_ja()
 aZ=cute.make_tiled_copy_tv(al,cute.make_layout(_w),cute.make_layout(8)).get_slice((tidx+_w-(_a0-_w))%_w)
 cute.arch.barrier()
 h=hist.iterator.toint()
 aG=aC*(_a//4)
 for gk in cutlass.range_constexpr(_b):
  for gj in cutlass.range_constexpr(4):
   le=vs[gk][gj]-ls
   if(le>=0)&(le<_l):
    _fP(h+le*4,Int32(1))
    if tidx+gk*_a0<aG:
     _fP(h+(_l+le)*4,Int32(1))
 cute.arch.barrier()
 _wM(gbar,bidx)
 if warp==0:
  c=hist[lane]
  nc=(c+_a1-1)//_a1
  pc=nc*_a1
  rc=pc
  O=(c+bw-1)//bw
  Z=O
  for o in cutlass.range_constexpr(5):
   a=_eS(rc,Int32(1<<o))
   b=_eS(Z,Int32(1<<o))
   if lane>=(1<<o):
    rc=rc+a
    Z=Z+b
  I=rc-pc
  F=Z-O
  aB=lane%_a
  t=aC+lane//_a
  au=(lane<_a*T)&(t<ah)
  e=Int32(-1)
  if au:
   e=own-ls
  ag=(e>=0)&(e<_l)
  aX=_aR(Int32(-1),I+hist[_l+lane],Int32(cutlass.select_(ag,e,Int32(0))))
  aS=_oP(e)
  ax=Int32(-1)
  if ag:
   ax=aX+aS
  if lane<_a*_aq:
   route_rows[aB,lane//_a]=ax
  cute.arch.barrier_arrive(barrier_id=2,number_of_threads=32+_w)
  if au:
   mPair[t*_a+aB]=ax
  N=const_expr(BK)
  u1=O*_dZ-cutlass.select_((O>0)&(c-(O-1)*bw<=N),Int32(_dZ//2),Int32(0))
  Q=u1
  for o in cutlass.range_constexpr(5):
   a=_eS(Q,Int32(1<<o))
   if lane>=(1<<o):
    Q=Q+a
  n1=_aR(Int32(-1),Q,Int32(31))
  V=cutlass.max(O-1,Int32(0))
  aO=_d2(c-V*bw,bw)
  a4=cutlass.select_(O>0,cutlass.select_(c-V*bw<=N,Int32(_g2//2),Int32(_g2)),Int32(0))
  aD=_g(mChunks)+Int64(max_chunks)*(_e*4)
  Y=cutlass.select_((O>0)&(c-V*bw<=8),Int32(_g2//2),Int32(0))
  for o in(16,8,4,2,1):
   Y=Y+cute.arch.shuffle_sync_bfly(Y,offset=o)
  cl=bidx//_b
  ae=Int32(-1)
  aN=Int32(0)
  ap=Int32(0)
  an=Int32(0)
  if cl<n1:
   pe=_i_(Q,cl)
   uu=cl-_aR(Int32(-1),Q-u1,pe)
   kc=uu//_dZ
   an=cutlass.min(bw,_aR(Int32(-1),c,pe)-kc*bw)
   ap=_aR(Int32(-1),I,pe)+kc*bw
   ae=((_aR(Int32(-1),F,pe)+kc)<<8)|cutlass.select_(an<=N,Int32(0x40),Int32(0))|(uu-kc*_dZ)
   aN=pe
  if lane==0:
   _dU(sinf,ae,aN,ap,an)
   _dU(sinf+16,n1+n1//2,cutlass.min(Y,gdim//_b),Int32(0),Int32(0))
  for qq in cutlass.range(bidx,_aR(Int32(-1),Z,Int32(31)),gdim,unroll=1):
   ee=_i_(Z,qq)
   k=qq-_aR(Int32(-1),F,ee)
   rq=cutlass.min(bw,_aR(Int32(-1),c,ee)-k*bw)
   aP=_aR(Int32(-1),I,ee)+k*bw
   u0=_aR(Int32(-1),Q-u1,ee)+k*_dZ
   nu=cutlass.select_(rq<=N,Int32(_dZ//2),Int32(_dZ))
   aM=(qq<<8)|cutlass.select_(rq<=N,Int32(0x40),Int32(0))
   kq=_d2(rq,bw)
   aq=_d2(Int32(bw),bw)
   ct=cutlass.select_(aq>kq,V,cutlass.select_(aq==kq,cutlass.min(cutlass.max(qq-F,Int32(0)),V),Int32(0)))*_g2
   ct=ct+cutlass.select_((aO>kq)|((aO==kq)&(F+O-1<qq)),a4,Int32(0))
   for o in(16,8,4,2,1):
    ct=ct+cute.arch.shuffle_sync_bfly(ct,offset=o)
   o2=ct
   if lane<nu:
    _fb(aD+Int64(u0+lane)*16,aM|lane,ee,aP,rq)
   if lane<nu//2:
    _fb(aD+Int64(n1+o2+lane)*16,aM|0x80|lane,ee,aP,rq)
  if bidx==0:
   for k in cutlass.range(O,unroll=1):
    mChunks[F+k]=lane
    mChunks[max_chunks+F+k]=I+k*bw
    mChunks[2*max_chunks+F+k]=cutlass.min(bw,c-k*bw)
   if lane==31:
    mMeta[_sA]=Z
    mMeta[_sB]=rc
    mMeta[_ll]=0
    mMeta[_aq]=Q+Q//2
    mMeta[_e]=Y
 elif am:
  cute.arch.barrier(barrier_id=2,number_of_threads=32+_w)
  for r in cutlass.range_constexpr(_aq):
   for s in cutlass.range_constexpr(_a):
    aQ=route_rows[s,r]
    if aQ>=0:
     cute.copy(al,xs[r],aZ.partition_D(mXg[aQ,None]))
  cute.arch.fence_proxy("async.global")
 elif(warp>=1)&(warp<=2):
  if bidx==0:
   for q in cutlass.range(tidx-32,2*max_chunks,64,unroll=1):
    mMeta[_c_+q]=0
@cute.kernel
def _uu(mX:cute.Tensor,mIds:cute.Tensor,mLs:cute.Tensor,mPair:cute.Tensor,mGbar:cute.Tensor,atom_xg:cute.CopyAtom,tXg:cute.Tensor,atom_in:cute.CopyAtom,tIn:cute.Tensor,atom_xg2:cute.CopyAtom,tXg2:cute.Tensor,atom_in2:cute.CopyAtom,tIn2:cute.Tensor,atom_tx:cute.CopyAtom,atom_ti:cute.CopyAtom,mXg:cute.Tensor,mW13q:cute.Tensor,mW13s:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,max_chunks:Int32,sB_layout_staged:cute.ComposedLayout,sBw_layout_staged:cute.ComposedLayout,atom_ys:cute.CopyAtom,tYs:cute.Tensor,atom_is:cute.CopyAtom,tIs:cute.Tensor,sE_layout:cute.ComposedLayout,storage_cls:cutlass.Constexpr,widths:cutlass.Constexpr):
 PX=_eB(widths)[0]
 ax=_eB(widths)[1]
 am,_,_=cute.arch.thread_idx()
 aP,_,_=cute.arch.block_idx()
 ak=cute.arch.make_warp_uniform(cute.arch.warp_idx())
 V=cute.arch.lane_idx()
 N=cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
 bD=cutlass.memory.SmemAllocator()
 F=bD.allocate(storage_cls)
 sB=F.sB.get_tensor(sB_layout_staged.outer,swizzle=sB_layout_staged.inner)
 aG=F.sB.get_tensor(sBw_layout_staged.outer,swizzle=sBw_layout_staged.inner)
 Q=F.sW.data_ptr().toint()
 aq=F.sB.data_ptr().toint()
 a6=F.hist.get_tensor(cute.make_layout(2*_l))
 aI=F.rrow.get_tensor(cute.make_layout((_a,_aq)))
 if am<2*_l:
  a6[am]=0
 cute.arch.griddepcontrol_wait()
 aA,_,_=cute.arch.grid_dim()
 bd,aY,a8,aZ=_ux(mX,mIds,mLs,am,ak,V,aP,aA)
 aH=_g(mGbar)
 gv=Int64(0)
 if ak==0:
  gv=_sZ(aH)
  cpasync.prefetch_descriptor(atom_xg)
  cpasync.prefetch_descriptor(atom_in)
  cpasync.prefetch_descriptor(atom_xg2)
  cpasync.prefetch_descriptor(atom_in2)
  cpasync.prefetch_descriptor(atom_tx)
  cpasync.prefetch_descriptor(atom_ti)
 if am==0:
  for i in cutlass.range_constexpr(_e):
   cute.arch.mbarrier_init(F.ubar.data_ptr()+i,1)
   cute.arch.mbarrier_init(F.ibar.data_ptr()+i,1)
  cute.arch.mbarrier_init(F.kbar.data_ptr(),1)
  for i in cutlass.range_constexpr(4):
   cute.arch.mbarrier_init(F.cvbar.data_ptr()+i,64)
   cute.arch.mbarrier_init(F.sfbar.data_ptr()+i,8)
  cute.arch.mbarrier_init_fence()
 bE=F.ubar.data_ptr().toint()
 aE=F.ibar.data_ptr().toint()
 aC=F.uinf.data_ptr().toint()
 bS=F.ucu.data_ptr().toint()
 bC=F.kbar.data_ptr().toint()
 aj=pipeline.PipelineTmaAsync.create(barrier_storage=F.mbar.data_ptr(),num_stages=PX,producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread,_b*8),tx_count=_a1*_aT*2+_C+_ag,cta_layout_vmnk=cute.make_layout((1,_b,1,1)),defer_sync=True,)
 pipeline.pipeline_init_arrive(cluster_shape_mn=(_b,1),is_relaxed=True)
 aF=_g(mMeta)
 a4=_g(mChunks)
 bF=a4+Int64(max_chunks)*(_e*4)
 aW=F.sinf.data_ptr().toint()
 _z8(mX,mPair,mMeta,mChunks,mXg,max_chunks,a6,aI,aW,aH,am,ak,V,aP,aA,bd,aY,a8,aZ,_a1)
 cute.arch.barrier()
 if am==0:
  _uw(aH)
 pipeline.pipeline_init_wait(cluster_shape_mn=(_b,1))
 if ak<4:
  cute.arch.warpgroup_reg_dealloc(40)
  if(ak==1)|(ak==3):
   _tU(Q,aq,F.sq.data_ptr().toint(),F.cvbar.data_ptr().toint(),F.sfbar.data_ptr().toint(),F.mbar.data_ptr().toint(),aE,aC,(ak//2)*32+V,PX)
  if ak==2:
   sE=F.sE.get_tensor(sE_layout.outer,swizzle=sE_layout.inner)
   ys,yg=cpasync.tma_partition(atom_ys,0,cute.make_layout(1),cute.group_modes(sE,0,2),cute.group_modes(cute.local_tile(tYs,(8,64),(None,None)),0,2))
   bM,ig=cpasync.tma_partition(atom_is,0,cute.make_layout(1),cute.group_modes(sE,0,2),cute.group_modes(cute.local_tile(tIs,(8,64),(None,None)),0,2))
   _wL(F.edsc.data_ptr().toint(),atom_ys,ys,yg,atom_is,bM,ig,aF,V,ax)
  if ak==0:
   _v5(aH,gv,aA)
   cute.arch.griddepcontrol_launch_dependents()
   aX,bI,bB,bJ=_A(aW)
   aT,aU,_,_=_A(aW+16)
   I=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer,PX)
   bA=_ud(atom_tx,F.mbar.data_ptr())
   bz=_ud(atom_ti,F.mbar.data_ptr())
   Z=Int32(0)
   cu=aP//_b
   while cu<aT+aU:
    bG=cu
    cs=cu-(aT-aU)
    cu=cutlass.select_(cs>=0,aT-aU+(cs>>1),cu)
    Y,e,r0,ap=aX,bI,bB,bJ
    if(Z!=0)|(aX<0):
     Y,e,r0,ap=_jO(bF+Int64(cu)*16)
    cu=bG
    Y=cutlass.select_(cs>=0,(Y&-64)|0x20|((Y&0x3F)*2+(cs&1)),Y)
    aB=(Y&0xA0)==0xA0
    g2=(Y&0x80)!=0
    q=Y>>8
    ag=cutlass.select_(aB,Y&0x1F,(Y&0x3F)*_b+N)
    _gf(aE+(Z%_e)*8,aC+(Z%_e)*16,V,Y,e,r0,ap)
    if g2:
     while _ez(aF+Int64(_c_+q)*4)<_ut:
      _bK(Int32(128))
     cute.arch.fence_proxy("async.global")
    au=_gK
    wq=_g(mW13q)
    ws=_g(mW13s)
    if g2:
     au=_jY
     wq=_g(mW2q)
     ws=_g(mW2s)
    aQ=Int64(e)*_bD*au+ag*_cl
    if ap<=8:
     bH=cutlass.select_(g2,bz,bA)
     bO=cutlass.select_(aB,N*(_bD//4),Int32(0))
     for bP in cutlass.range(cutlass.select_(aB,Int32(_bD//4),Int32(_bD//2)),unroll=1):
      kp=bO+bP
      aj.sync_object_empty.wait(I.index,I.phase)
      ah=aj.producer_get_barrier(I).toint()
      xs=aq+I.index*(_a1*_aT*2)
      if V==0:
       _ac(ah,Int32(4*(_C+_ag)+8*2*2*_aT))
       ay=aQ+Int64(ag*_cl)+Int64(2*kp)*au
       for hb in cutlass.range_constexpr(4):
        az=Q+I.index*(_C+_ag)
        if const_expr(hb>0):
         az=xs+_lN+(hb-1)*(_C+_ag)
        br=ay+Int64((hb//2)*_cl)+Int64(hb%2)*au
        _an(az,wq+br*_as,Int32(_C),ah)
        _an(az+_C,ws+br*_am,Int32(_ag),ah)
       _C5(xs,bH,r0,2*kp,ah)
      I.advance()
    elif ap<=BK:
     bo=cute.group_modes(cute.local_tile(sB,(BK,_aT,PX),(0,0,0)),0,2)
     aM,aK=cpasync.tma_partition(atom_xg2,N,cute.make_layout(_b),bo,cute.group_modes(cute.local_tile(tXg2,(BK,_aT),(r0//BK,None)),0,2))
     aN,aL=cpasync.tma_partition(atom_in2,N,cute.make_layout(_b),bo,cute.group_modes(cute.local_tile(tIn2,(BK,_aT),(r0//BK,None)),0,2))
     for kb in cutlass.range(_bD,unroll=1):
      aj.sync_object_empty.wait(I.index,I.phase)
      aj.sync_object_full.arrive_and_expect_tx(I.index,_fG+2*(_C+_ag))
      ah=aj.producer_get_barrier(I)
      if V==0:
       ay=aQ+Int64(ag*_cl)+Int64(kb)*au
       az=Q+I.index*(_C+_ag)
       xt=aq+I.index*(_a1*_aT*2)+_fG
       _an(az,wq+ay*_as,Int32(_C),ah.toint())
       _an(az+_C,ws+ay*_am,Int32(_ag),ah.toint())
       _an(xt,wq+(ay+_cl)*_as,Int32(_C),ah.toint())
       _an(xt+_C,ws+(ay+_cl)*_am,Int32(_ag),ah.toint())
      if g2:
       cute.copy(atom_in2,aL[(None,kb)],aN[(None,I.index)],tma_bar_ptr=ah,mcast_mask=cutlass.Int16((1<<_b)-1))
      else:
       cute.copy(atom_xg2,aK[(None,kb)],aM[(None,I.index)],tma_bar_ptr=ah,mcast_mask=cutlass.Int16((1<<_b)-1))
      I.advance()
    else:
     aM,aK=cpasync.tma_partition(atom_xg,N,cute.make_layout(_b),cute.group_modes(sB,0,2),cute.group_modes(cute.local_tile(tXg,(_a1,_aT),(r0//_a1,None)),0,2))
     aN,aL=cpasync.tma_partition(atom_in,N,cute.make_layout(_b),cute.group_modes(sB,0,2),cute.group_modes(cute.local_tile(tIn,(_a1,_aT),(r0//_a1,None)),0,2))
     for kb in cutlass.range(_bD,unroll=1):
      aj.producer_acquire(I)
      ah=aj.producer_get_barrier(I)
      if V==0:
       ay=aQ+Int64(kb)*au
       az=Q+I.index*(_C+_ag)
       _an(az,wq+ay*_as,Int32(_C),ah.toint())
       _an(az+_C,ws+ay*_am,Int32(_ag),ah.toint())
      if g2:
       cute.copy(atom_in,aL[(None,kb)],aN[(None,I.index)],tma_bar_ptr=ah,mcast_mask=cutlass.Int16((1<<_b)-1))
      else:
       cute.copy(atom_xg,aK[(None,kb)],aM[(None,I.index)],tma_bar_ptr=ah,mcast_mask=cutlass.Int16((1<<_b)-1))
      aj.producer_commit(I)
      I.advance()
    Z=Z+1
    cu=_iQ(N,V,aF+_ll*4,bE+((Z-1)%_e)*8,bS+((Z-1)%_e)*4,((Z-1)//_e)%2)+aA//_b
   _gf(aE+(Z%_e)*8,aC+(Z%_e)*16,V,Int32(-1),Int32(0),Int32(0),Int32(0))
   aj.producer_tail(I)
 else:
  cute.arch.warpgroup_reg_alloc(232)
  al=_mx_dc.replace(aj,is_signaling_thread=_fR(V&0x1E)==0,consumer_mask=_fR(V&1))
  rb=ak-4
  ae=Int32(0)
  a7=Int32(0)
  Z=Int32(0)
  Y=_cf(aE+(Z%_e)*8,aC+(Z%_e)*16,(Z//_e)%2)
  while Y>=0:
   g2=(Y&0x80)!=0
   q=Y>>8
   aB=cutlass.select_((Y&0xA0)==0xA0,Int32(1),Int32(0))
   ag=cutlass.select_(aB!=0,Y&0x1F,(Y&0x3F)*_b+N)
   bR=ag+cutlass.select_((Y&0x40)!=0,ag+0x20000,Int32(0))
   aR=_A(aC+(Z%_e)*16)
   e,r0,O=aR[1],aR[2],aR[3]
   if O<=8:
    _tT(al,ae,aq,Q,rb,V,g2,e,r0,O,ag,mGs13,mGs2,mInter,mY,PX,aB,N,bC,a7,F.sq.data_ptr().toint(),F.cvbar.data_ptr().toint(),F.sfbar.data_ptr().toint())
   elif O<=16:
    _cL(al,_bd(16),sB,aG,ae,Q,rb,V,g2,e,r0,O,ag,mGs13,mGs2,mInter,mY,16,True,PX,ax)
   elif O<=32:
    _cL(al,_bd(32),sB,aG,ae,Q,rb,V,g2,e,r0,O,ag,mGs13,mGs2,mInter,mY,32,True,PX,ax)
   elif O<=48:
    _cL(al,_bd(48),sB,aG,ae,Q,rb,V,g2,e,r0,O,ag,mGs13,mGs2,mInter,mY,48,True,PX,ax)
   elif O<=64:
    _cL(al,_bd(64),sB,aG,ae,Q,rb,V,g2,e,r0,O,ag,mGs13,mGs2,mInter,mY,64,True,PX,ax)
   elif O<=96:
    _cL(al,_bd(96),sB,aG,ae,Q,rb,V,g2,e,r0,O,ag,mGs13,mGs2,mInter,mY,96,True,PX,ax)
   else:
    _cL(al,_bd(128),sB,aG,ae,Q,rb,V,g2,e,r0,O,ag,mGs13,mGs2,mInter,mY,128,True,PX,ax)
   ae=ae+cutlass.select_(O<=8,Int32(_bD//2)>>aB,Int32(_bD))
   if O<=8:
    cute.arch.fence_proxy("async.global")
    cute.arch.barrier(barrier_id=1,number_of_threads=256)
    if(am==128)&((aB==0)|(N==0)):
     if not g2:
      _a_(aF+Int64(_c_+q)*4,Int32(2))
     else:
      _a_(aF+Int64(_c_+max_chunks+r0//128)*4,Int32(2))
   else:
    if am==128:
     _dU(F.edsc.data_ptr().toint(),r0,O,bR+cutlass.select_(g2,Int32(0x10000),Int32(0)),cutlass.select_(g2,max_chunks+r0//128,q))
    cute.arch.barrier_arrive(barrier_id=_h2,number_of_threads=_bW)
   a7=a7+aB
   Z=Z+1
   Y=_cf(aE+(Z%_e)*8,aC+(Z%_e)*16,(Z//_e)%2)
  cute.arch.barrier(barrier_id=_eD,number_of_threads=_bW)
  if am==128:
   _dU(F.edsc.data_ptr().toint(),Int32(0),Int32(-1),Int32(0),Int32(-1))
  cute.arch.barrier_arrive(barrier_id=_h2,number_of_threads=_bW)
@cute.jit
def _cL(pipe,tiled_mma:cute.TiledMma,sB:cute.Tensor,sBw:cute.Tensor,kcount:Int32,sW_base:Int32,rb:Int32,lane:Int32,g2,e:Int32,r0:Int32,nrows:Int32,tile:Int32,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,NV:cutlass.Constexpr,PF:cutlass.Constexpr,PX:cutlass.Constexpr,EBOX:cutlass.Constexpr):
 ba=const_expr(NV>_a1)
 T2=const_expr(NV<=BK)
 wg=rb//4
 g=lane//4
 t4=lane%4
 Y=(t4&1)*514+16704
 V=(t4>>1)*4
 ap=tiled_mma.get_slice(wg*128)
 a8=cute.local_tile(sB,(NV,_aT,PX),(0,0,0))
 al=tiled_mma.make_fragment_B(ap.partition_B(a8))
 aC=ap.partition_shape_A((_fe,_aT))
 ag=[tiled_mma.make_fragment_A(aC),tiled_mma.make_fragment_A(aC)]
 aw=[cute.recast_tensor(ag[0],Uint32),cute.recast_tensor(ag[1],Uint32)]
 N=cute.make_rmem_tensor(ap.partition_shape_C((_fe,NV)),Float32)
 N.fill(0.0)
 tiled_mma.set(warpgroup.Field.ACCUMULATE,True)
 ak=pipeline.PipelineState(PX,kcount,kcount%PX,(kcount//PX)%2)
 aO=pipeline.PipelineState(PX,kcount,kcount%PX,(kcount//PX)%2)
 Q=Int32(16)
 if const_expr(T2):
  Z=cute.make_rmem_tensor(ap.partition_shape_C((_fe,NV)),Float32)
  Z.fill(0.0)
  an=sW_base-PX*(_a1*_aT*2)
  ph=(kcount//PX)%2
  gb=Int32(0)
  pipe.consumer_wait(pipeline.PipelineState(PX,kcount,0,ph))
  w=_A(sW_base+rb*_as+lane*16)
  sv=_aW(Y,V,Q,sW_base+_C+rb*_am+g*8)
  x=_A(an+_fG+rb*_as+lane*16)
  xv=_aW(Y,V,Q,an+_fG+_C+rb*_am+g*8)
  for kg in cutlass.range(_bD//2-1,unroll=1):
   aK=(gb+2)&7
   aM=ph^((gb+2)>>3)
   for j in cutlass.range_constexpr(2):
    for F in cutlass.range_constexpr(4):
     O=_ce(w[F],sv[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[0][r+4*F]=Uint32(O[r])
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[0][(None,None,F)],al[(None,None,F,gb+j)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if const_expr(j==1):
     pipe.consumer_release(pipeline.PipelineState(PX,kcount,gb,ph))
    if const_expr(j==0):
     if kg>0:
      pipe.consumer_release(pipeline.PipelineState(PX,kcount,(gb+7)&7,ph))
    for F in cutlass.range_constexpr(4):
     O=_ce(x[F],xv[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[1][r+4*F]=Uint32(O[r])
    ax=pipeline.PipelineState(PX,kcount,gb+1,ph)
    if const_expr(j==1):
     ax=pipeline.PipelineState(PX,kcount,aK,aM)
    pipe.consumer_wait(ax)
    st=sW_base+ax.index*(_C+_ag)
    xt=an+ax.index*(_a1*_aT*2)+_fG
    w=_A(st+rb*_as+lane*16)
    sv=_aW(Y,V,Q,st+_C+rb*_am+g*8)
    x=_A(xt+rb*_as+lane*16)
    xv=_aW(Y,V,Q,xt+_C+rb*_am+g*8)
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,Z,ag[1][(None,None,F)],al[(None,None,F,gb+j)],Z)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
   gb=aK
   ph=aM
  for j in cutlass.range_constexpr(2):
   for F in cutlass.range_constexpr(4):
    O=_ce(w[F],sv[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[0][r+4*F]=Uint32(O[r])
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[0][(None,None,F)],al[(None,None,F,6+j)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(pipeline.PipelineState(PX,kcount,5+j,ph))
   for F in cutlass.range_constexpr(4):
    O=_ce(x[F],xv[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[1][r+4*F]=Uint32(O[r])
   if const_expr(j<1):
    pipe.consumer_wait(pipeline.PipelineState(PX,kcount,7,ph))
    st=sW_base+7*(_C+_ag)
    xt=an+7*(_a1*_aT*2)+_fG
    w=_A(st+rb*_as+lane*16)
    sv=_aW(Y,V,Q,st+_C+rb*_am+g*8)
    x=_A(xt+rb*_as+lane*16)
    xv=_aW(Y,V,Q,xt+_C+rb*_am+g*8)
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,Z,ag[1][(None,None,F)],al[(None,None,F,6+j)],Z)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
  warpgroup.wait_group(0)
  pipe.consumer_release(pipeline.PipelineState(PX,kcount,7,ph))
 elif const_expr(PF and not ba and NV<=96 and PX==8):
  ph=(kcount//PX)%2
  gb=Int32(0)
  pipe.consumer_wait(pipeline.PipelineState(PX,kcount,0,ph))
  w=_A(sW_base+rb*_as+lane*16)
  sv=_aW(Y,V,Q,sW_base+_C+rb*_am+g*8)
  w0,w1,w2,w3=w[0],w[1],w[2],w[3]
  s0,s1=sv[0],sv[1]
  for kg in cutlass.range(_bD//2-1,unroll=1):
   aK=(gb+2)&7
   aM=ph^((gb+2)>>3)
   for j in cutlass.range_constexpr(2):
    aA,az=(w0,w1,w2,w3),(s0,s1)
    for F in cutlass.range_constexpr(4):
     O=_ce(aA[F],az[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[j%2][r+4*F]=Uint32(O[r])
    ax=pipeline.PipelineState(PX,kcount,gb+(j+1),ph)
    if const_expr(j==1):
     ax=pipeline.PipelineState(PX,kcount,aK,aM)
    pipe.consumer_wait(ax)
    st=sW_base+ax.index*(_C+_ag)
    w=_A(st+rb*_as+lane*16)
    sv=_aW(Y,V,Q,st+_C+rb*_am+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[j%2][(None,None,F)],al[(None,None,F,gb+j)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if const_expr(j>0):
     pipe.consumer_release(pipeline.PipelineState(PX,kcount,gb+(j-1),ph))
    if const_expr(j==0):
     if kg>0:
      pipe.consumer_release(pipeline.PipelineState(PX,kcount,(gb+7)&7,ph))
   gb=aK
   ph=aM
  for j in cutlass.range_constexpr(2):
   aA,az=(w0,w1,w2,w3),(s0,s1)
   for F in cutlass.range_constexpr(4):
    O=_ce(aA[F],az[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[j%2][r+4*F]=Uint32(O[r])
   if const_expr(j<1):
    pipe.consumer_wait(pipeline.PipelineState(PX,kcount,7+j,ph))
    st=sW_base+(7+j)*(_C+_ag)
    w=_A(st+rb*_as+lane*16)
    sv=_aW(Y,V,Q,st+_C+rb*_am+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[j%2][(None,None,F)],al[(None,None,F,6+j)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(pipeline.PipelineState(PX,kcount,5+j,ph))
  warpgroup.wait_group(0)
  pipe.consumer_release(pipeline.PipelineState(PX,kcount,7,ph))
 else:
  pipe.consumer_wait(ak)
  sb=ak.index
  st=sW_base+sb*(_C+_ag)
  w=_A(st+rb*_as+lane*16)
  sv=_aW(Y,V,Q,st+_C+rb*_am+g*8)
  w0,w1,w2,w3=w[0],w[1],w[2],w[3]
  s0,s1=sv[0],sv[1]
  for bd in cutlass.range(_bD//2-1,unroll=1):
   for h in cutlass.range_constexpr(2):
    aA,az=(w0,w1,w2,w3),(s0,s1)
    for F in cutlass.range_constexpr(4):
     O=_ce(aA[F],az[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[h][r+4*F]=Uint32(O[r])
    aW=sb
    ak.advance()
    pipe.consumer_wait(ak)
    sb=ak.index
    st=sW_base+sb*(_C+_ag)
    w=_A(st+rb*_as+lane*16)
    sv=_aW(Y,V,Q,st+_C+rb*_am+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[h][(None,None,F)],al[(None,None,F,aW)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if bd>0 or h==1:
     pipe.consumer_release(aO)
     aO.advance()
  for h in cutlass.range_constexpr(2):
   aA,az=(w0,w1,w2,w3),(s0,s1)
   for F in cutlass.range_constexpr(4):
    O=_ce(aA[F],az[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[h][r+4*F]=Uint32(O[r])
   aW=sb
   if const_expr(h==0):
    ak.advance()
    pipe.consumer_wait(ak)
    sb=ak.index
    st=sW_base+sb*(_C+_ag)
    w=_A(st+rb*_as+lane*16)
    sv=_aW(Y,V,Q,st+_C+rb*_am+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[h][(None,None,F)],al[(None,None,F,aW)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(aO)
   aO.advance()
  warpgroup.wait_group(0)
  pipe.consumer_release(aO)
 a5=sW_base+(PX*(_C+_ag)+1023)//1024*1024
 a4=g%2
 bh=cutlass.select_(a4==1,Int32(0x3276),Int32(0x5410))
 w=2*t4+a4
 if g2:
  gs=mGs2[e]
  JS=const_expr(min(NV//8,EBOX//2))
  ps=[]
  for j in cutlass.range_constexpr(JS):
   for hh in cutlass.range_constexpr(2):
    ps.append(_ah(N[4*j+2*hh]*gs,N[4*j+2*hh+1]*gs))
  ws=[]
  for j in cutlass.range_constexpr(JS,NV//8):
   for hh in cutlass.range_constexpr(2):
    p=_ah(N[4*j+2*hh]*gs,N[4*j+2*hh+1]*gs)
    q=cute.arch.shuffle_sync_bfly(p,4)
    ws.append(_dT(p,q,bh))
  mi=lane//8
  ri=lane%8
  so=a5+(rb//4)*1024+(mi//2)*2048+ri*128+(((rb%4)*2+mi%2)^ri)*16
  aN=[]
  if const_expr(T2):
   for j in cutlass.range_constexpr(JS):
    for hh in cutlass.range_constexpr(2):
     aN.append(_ah(Z[4*j+2*hh]*gs,Z[4*j+2*hh+1]*gs))
  cute.arch.barrier(barrier_id=_eD,number_of_threads=_bW)
  for j in cutlass.range_constexpr(0,JS-1,2):
   _eH(so+j*2048,ps[2*j],ps[2*j+1],ps[2*j+2],ps[2*j+3])
  if const_expr(T2):
   for j in cutlass.range_constexpr(0,JS-1,2):
    _eH(so+_g3*1024+j*2048,aN[2*j],aN[2*j+1],aN[2*j+2],aN[2*j+3])
  _eR()
 else:
  gs=mGs13[e]
  ws=[]
  for j in cutlass.range_constexpr(NV//8):
   ws.append(_ah(_aG(N[4*j]*gs,N[4*j+2]*gs),_aG(N[4*j+1]*gs,N[4*j+3]*gs)))
  mi=lane//8
  ri=lane%8
  so=a5+mi*1024+ri*128+(rb^ri)*16
  aB=[]
  if const_expr(T2):
   for j in cutlass.range_constexpr(NV//8):
    aB.append(_ah(_aG(Z[4*j]*gs,Z[4*j+2]*gs),_aG(Z[4*j+1]*gs,Z[4*j+3]*gs)))
  cute.arch.barrier(barrier_id=_eD,number_of_threads=_bW)
  for j in cutlass.range_constexpr(0,NV//8-3,4):
   _eH(so+j*1024,ws[j],ws[j+1],ws[j+2],ws[j+3])
  if const_expr(NV//8%4==2):
   _kY(so+(NV//8-2)*1024,ws[NV//8-2],ws[NV//8-1])
  if const_expr(T2):
   for j in cutlass.range_constexpr(0,NV//8-3,4):
    _eH(so+(_g3+j)*1024,aB[j],aB[j+1],aB[j+2],aB[j+3])
   if const_expr(NV//8%4==2):
    _kY(so+(_g3+NV//8-2)*1024,aB[NV//8-2],aB[NV//8-1])
  _eR()
@cute.jit
def _tU(sW_base:Int32,sB_base:Int32,sq:Int32,cvbar:Int32,sfbar:Int32,fbar:Int32,ibar:Int32,uinf:Int32,h:Int32,PX:cutlass.Constexpr):
 O=_dg()
 F=Int32(0)
 I=Int32(0)
 so=(h>>3)*_am+(h&7)*8
 V=_cf(ibar+(I%_e)*8,uinf+(I%_e)*16,(I//_e)%2)
 while V>=0:
  Y=cutlass.select_((V&0xA0)==0xA0,Int32(1),Int32(0))
  ae=_A(uinf+(I%_e)*16)
  Q=ae[3]
  if Q<=8:
   for i in cutlass.range(Int32(_bD//2)>>Y,unroll=1):
    si=(F+i)&(PX-1)
    _eT(fbar+si*8,((F+i)//PX)&1)
    N=i&3
    _eT(sfbar+N*8,((i>>2)+1)&1)
    xs=sB_base+si*(_a1*_aT*2)
    for Z in cutlass.range_constexpr(4):
     st=sW_base+si*(_C+_ag)
     if const_expr(Z>0):
      st=xs+_lN+(Z-1)*(_C+_ag)
     r=_dp(st+_C+so)
     _dU(sq+N*4096+Z*1024+h*16,_dj(r[0],O,False),_dj(r[0],O,True),_dj(r[1],O,False),_dj(r[1],O,True))
    _fQ(cvbar+N*8,Int32(1))
  F=F+cutlass.select_(Q<=8,Int32(_bD//2)>>Y,Int32(_bD))
  I=I+1
  V=_cf(ibar+(I%_e)*8,uinf+(I%_e)*16,(I//_e)%2)
@cute.jit
def _tT(pipe,kcount:Int32,sB_base:Int32,sW_base:Int32,rb:Int32,lane:Int32,g2,e:Int32,r0:Int32,nrows:Int32,tile:Int32,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,PX:cutlass.Constexpr,ksp:Int32,rank:Int32,kbar:Int32,nks:Int32,sq:Int32,cvbar:Int32,sfbar:Int32):
 lane=_oh()
 g=lane//4
 t4=lane%4
 xo=(lane%8)*128+((lane//8)^(lane%8))*16
 F=cute.make_rmem_tensor((16,),Float32)
 F.fill(0.0)
 ph=(kcount//PX)%2
 gb=Int32(0)
 az=_dg()
 ay=az*264+4
 for kg in cutlass.range(Int32(_bD//4)>>ksp,unroll=1):
  for j in cutlass.range_constexpr(2):
   aD=pipeline.PipelineState(PX,kcount,gb+j,ph)
   _eT(cvbar+(((kg&1)<<1)+j)*8,(kg>>1)&1)
   si=gb+j
   xs=sB_base+si*(_a1*_aT*2)
   wl=[]
   an=[]
   for hb in cutlass.range_constexpr(4):
    st=sW_base+si*(_C+_ag)
    if const_expr(hb>0):
     st=xs+_lN+(hb-1)*(_C+_ag)
    wl.append(_A(st+rb*_as+lane*16))
    an.append([_B(sq+(((kg&1)<<1)+j)*4096+hb*1024+rb*128+g*16+t4*4)]*4)
   al=[]
   for bb in cutlass.range_constexpr(2):
    xb=xs+bb*1024
    al.append([_cW(xb+xo),_cW(xb+(xo^64))])
   pipe.consumer_release(aD)
   _fQ(sfbar+(((kg&1)<<1)+j)*8,cutlass.select_(lane==0,Int32(1),Int32(0)))
   for bb in cutlass.range_constexpr(2):
    for ks in cutlass.range_constexpr(4):
     for h in cutlass.range_constexpr(2):
      w=wl[2*h+bb]
      sv=an[2*h+bb]
      b=al[bb][ks//2]
      a=_ib(w[ks],sv[ks],ay)
      ao=const_expr(8*h+4*(ks%2))
      d=_c8(a,b[2*(ks%2)],b[2*(ks%2)+1],[F[ao+i]for i in range(4)])
      for i in cutlass.range_constexpr(4):
       F[ao+i]=d[i]
  ph=ph^((gb+2)>>3)
  gb=(gb+2)&7
 if ksp!=0:
  ka=sW_base+(PX*(_C+_ag)+1023)//1024*1024+_qQ+(rb*32+lane)*32
  if rank!=0:
   _jR(ka,kbar,[F[8*h+i]+F[8*h+4+i]for h in range(2)for i in range(4)])
  else:
   if(rb==0)&(lane==0):
    _ac(kbar,Int32(256*32))
   _jS(kbar,nks%2)
   for h in cutlass.range_constexpr(2):
    v=_A(ka+16*h)
    for i in cutlass.range_constexpr(4):
     F[8*h+i]=F[8*h+i]+_bu(v[i])
 N=g%2
 am=cutlass.select_(N==1,Int32(0x3276),Int32(0x5410))
 if g2:
  Q=mGs2[e]
  V=[]
  for h in cutlass.range_constexpr(2):
   for O in cutlass.range_constexpr(2):
    p=_ah((F[8*h+2*O]+F[8*h+4+2*O])*Q,(F[8*h+2*O+1]+F[8*h+4+2*O+1])*Q)
    V.append((p,cute.arch.shuffle_sync_bfly(p,4)))
  if(2*t4+N<nrows)&((ksp==0)|(rank==0)):
   for h in cutlass.range_constexpr(2):
    h0=((2*tile+h)*_cl+rb)*16+g
    ya=_g(mY)+(Int64(r0+2*t4+N)*_o+h0-N)*2
    for O in cutlass.range_constexpr(2):
     _aU(ya+Int64(8*O)*2,_dT(V[2*h+O][0],V[2*h+O][1],am))
 else:
  Q=mGs13[e]
  V=[]
  for h in cutlass.range_constexpr(2):
   Y=[F[8*h+i]+F[8*h+4+i]for i in range(4)]
   p=_ah(_aG(Y[0]*Q,Y[2]*Q),_aG(Y[1]*Q,Y[3]*Q))
   V.append((p,cute.arch.shuffle_sync_bfly(p,4)))
  if(2*t4+N<nrows)&((ksp==0)|(rank==0)):
   for h in cutlass.range_constexpr(2):
    f=((2*tile+h)*_cl+rb)*8+g
    ia=_g(mInter)+(Int64(r0+2*t4+N)*_o+f-N)*2
    _aU(ia,_dT(V[h][0],V[h][1],am))
@cute.jit
def _uv(mX:cute.Tensor,mIds:cute.Tensor,mLs:cute.Tensor,mPair:cute.Tensor,mGbar:cute.Tensor,mXg:cute.Tensor,mInter:cute.Tensor,mW13q:cute.Tensor,mW13s:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,max_chunks:Int32,n_clusters:Int32,stream,widths:cutlass.Constexpr):
 PX,an=_eB(widths)
 I=cutlass.tensor_utils.LayoutEnum.from_tensor(mXg)
 sB_layout_staged=sm90_utils.make_smem_layout_b(I,(_fe,_a1,_aT),BFloat16,PX)
 F=sm90_utils.make_smem_layout_b(I,(_fe,_us,_aT),BFloat16,PX//2)
 N=cute.slice_(sB_layout_staged,(None,None,0))
 op=cpasync.CopyBulkTensorTileG2SMulticastOp()
 ak,ax=cpasync.make_tiled_tma_atom(op,mXg,N,(_a1,_aT),num_multicast=_b)
 ae,au=cpasync.make_tiled_tma_atom(op,mInter,N,(_a1,_aT),num_multicast=_b)
 Y=cute.slice_(sm90_utils.make_smem_layout_b(I,(_fe,BK,_aT),BFloat16,1),(None,None,0))
 V,aq=cpasync.make_tiled_tma_atom(op,mXg,Y,(BK,_aT),num_multicast=_b)
 Q,ap=cpasync.make_tiled_tma_atom(op,mInter,Y,(BK,_aT),num_multicast=_b)
 Z=cute.make_composed_layout(cute.make_swizzle(3,4,3),0,cute.make_layout((64,8,2),stride=(1,64,512)))
 aj,_=cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(),cute.make_tensor(mXg.iterator,cute.make_layout((64,mXg.shape[0],_o//64),stride=(1,_o,64))),Z,(64,8,2))
 ah,_=cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(),cute.make_tensor(mInter.iterator,cute.make_layout((64,mInter.shape[0],_o//64),stride=(1,_o,64))),Z,(64,8,2))
 sE_layout=sm90_utils.make_smem_layout_epi(BFloat16,cutlass.tensor_utils.LayoutEnum.from_tensor(mY),(8,64),an)
 O=cute.slice_(sE_layout,(None,None,0))
 al,ay=cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(),mY,O,(8,64))
 ag,aw=cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(),mInter,O,(8,64))
 @cute.struct
 class Storage:
  mbar:cute.struct.MemRange[cutlass.Int64,PX*2]
  edsc:cute.struct.MemRange[Int32,4]
  ubar:cute.struct.MemRange[cutlass.Int64,_e]
  ucu:cute.struct.MemRange[Int32,_e]
  ibar:cute.struct.MemRange[cutlass.Int64,_e]
  uinf:cute.struct.MemRange[Int32,4*_e]
  kbar:cute.struct.MemRange[cutlass.Int64,1]
  cvbar:cute.struct.MemRange[cutlass.Int64,4]
  sfbar:cute.struct.MemRange[cutlass.Int64,4]
  sinf:cute.struct.Align[cute.struct.MemRange[Int32,8],16]
  hist:cute.struct.MemRange[Int32,2*_l]
  rrow:cute.struct.MemRange[Int32,_a*_aq]
  sB:cute.struct.Align[cute.struct.MemRange[BFloat16,cute.cosize(sB_layout_staged)],1024]
  sW:cute.struct.Align[cute.struct.MemRange[Uint8,PX*(_C+_ag)],128]
  sE:cute.struct.Align[cute.struct.MemRange[BFloat16,cute.cosize(sE_layout)],1024]
  sq:cute.struct.Align[cute.struct.MemRange[Int32,4*1024],1024]
 _uu(mX,mIds,mLs,mPair,mGbar,ak,ax,ae,au,V,aq,Q,ap,aj,ah,mXg,mW13q,mW13s,mW2q,mW2s,mGs13,mGs2,mInter,mY,mMeta,mChunks,max_chunks,sB_layout_staged,F,al,ay,ag,aw,sE_layout,Storage,widths).launch(grid=(n_clusters*_b,1,1),block=(_a0,1,1),cluster=(_b,1,1),stream=stream,use_pdl=True)
@cute.kernel
def _sX(mY:cute.Tensor,mPair:cute.Tensor,mW:cute.Tensor,mNw:cute.Tensor,mOut:cute.Tensor,eps:Float32,mMeta:cute.Tensor,max_chunks:Int32):
 _H()
 cute.arch.griddepcontrol_launch_dependents()
 aN,_,_=cute.arch.thread_idx()
 ak,_,_=cute.arch.block_idx()
 ae,_,_=cute.arch.grid_dim()
 aE=cute.arch.make_warp_uniform(cute.arch.warp_idx())
 ag=cute.arch.lane_idx()
 a8=cutlass.utils.SmemAllocator()
 ba=a8.allocate_tensor(Int64,cute.make_layout(_pS//8),byte_alignment=128)
 O=ba.iterator.toint()
 ax=O+_pP
 au=O+_oW
 aC=O+_pQ
 aQ=O+_qP
 a5=O+_pR
 if aN==0:
  for k in cutlass.range_constexpr(_a):
   _L(ax+k*8,Int32(1))
   _L(au+k*8,Int32(_e))
  cute.arch.mbarrier_init_fence()
 cute.arch.barrier()
 al=(mOut.shape[0]-ak+ae-1)//ae
 if aE==_l9:
  aA=ag//_a
  sl=ag%_a
  aM=_g(mPair)
  aX=_g(mW)
  y=_g(mY)
  aS=_g(mMeta)+Int64(_c_+max_chunks)*4
  aF=Int32(-1)
  aG=Float32(0.0)
  if aA<al:
   i0=Int64(ak+aA*ae)*_a+sl
   aF=_bP(aM+i0*4)
   aG=_i1(aX+i0*4)
  Z=Int32(0)
  aw=Int32(0)
  aj=Int32(0)
  for aT in cutlass.range((al+3)//4,unroll=1):
   az=aF
   br=aG
   aF=Int32(-1)
   aG=Float32(0.0)
   jn=4*aT+4+aA
   if jn<al:
    i1=Int64(ak+jn*ae)*_a+sl
    aF=_bP(aM+i1*4)
    aG=_i1(aX+i1*4)
   a9=cute.arch.vote_ballot_sync(az>=0)
   for g in cutlass.range_constexpr(4):
    jj=4*aT+g
    if jj<al:
     aK=(a9>>(8*g))&0xFF
     n=cute.arch.popc(aK)
     st=jj%_a
     while(jj-aj>=_a)|(Z+n-aw>_V):
      _h(au+(aj%_a)*8,(aj//_a)%2)
      aw=aw+(_B(aC+(aj%_a)*4)&0xFF)
      aj=aj+1
     aU=cute.arch.popc(aK&((Int32(1)<<sl)-1))
     if aA==g:
      if az>=0:
       _ax(aQ+(st*_a+aU)*4,br)
     cute.arch.sync_warp()
     if ag==0:
      _x(aC+st*4,n|((Z%_V)<<8))
      _ac(ax+st*8,n*(_o*2))
     cute.arch.sync_warp()
     if aA==g:
      if az>=0:
       while _ez(aS+Int64(az//128)*4)<_o//128:
        _bK(Int32(256))
       cute.arch.fence_proxy("async.global")
       _a3(O+((Z+aU)%_V)*(_o*2),y+Int64(az)*(_o*2),Int32(_o*2),ax+st*8)
     Z=Z+n
 else:
  gi=aE//_e
  wi=aE%_e
  gt=aN%(_e*32)
  aI=[(c*_e*32+gt)*8 for c in range(_dE)]
  w=[mNw[aI[c]+k]for c in range(_dE)for k in range(8)]
  bo=_g(mOut)
  F=cute.make_rmem_tensor((8*_dE,),Float32)
  for jj in cutlass.range(gi,al,_b,unroll=1):
   t=ak+jj*ae
   st=jj%_a
   _h(ax+st*8,(jj//_a)%2)
   aV=_B(aC+st*4)
   n=aV&0xFF
   aq=aV>>8
   pb=a5+(gi*2+(jj//_b)%2)*(_a*_e*4)
   for i2 in cutlass.range(n//2,unroll=1):
    i=2*i2
    V=[]
    for j in cutlass.range_constexpr(2):
     I=aq+i+j
     V.append(O+cutlass.select_(I>=_V,I-_V,I)*(_o*2)+gt*16)
    ps=[Float32(0.0)for _ in range(2)]
    for c in cutlass.range_constexpr(_dE):
     qs=[_A(V[j]+c*_e*512)for j in range(2)]
     for k in cutlass.range_constexpr(4):
      for j in cutlass.range_constexpr(2):
       lo,hi=_bA(qs[j][k])
       u0=lo*w[8*c+2*k]
       u1=hi*w[8*c+2*k+1]
       ps[j]=ps[j]+u0*u0+u1*u1
    for o in(16,8,4,2,1):
     for j in cutlass.range_constexpr(2):
      ps[j]=ps[j]+cute.arch.shuffle_sync_bfly(ps[j],offset=o)
    if ag==0:
     for j in cutlass.range_constexpr(2):
      _ax(pb+((i+j)*_e+wi)*4,ps[j])
   if n%2==1:
    i=n-1
    V=[]
    for j in cutlass.range_constexpr(1):
     I=aq+i+j
     V.append(O+cutlass.select_(I>=_V,I-_V,I)*(_o*2)+gt*16)
    ps=[Float32(0.0)for _ in range(1)]
    for c in cutlass.range_constexpr(_dE):
     qs=[_A(V[j]+c*_e*512)for j in range(1)]
     for k in cutlass.range_constexpr(4):
      for j in cutlass.range_constexpr(1):
       lo,hi=_bA(qs[j][k])
       u0=lo*w[8*c+2*k]
       u1=hi*w[8*c+2*k+1]
       ps[j]=ps[j]+u0*u0+u1*u1
    for o in(16,8,4,2,1):
     for j in cutlass.range_constexpr(1):
      ps[j]=ps[j]+cute.arch.shuffle_sync_bfly(ps[j],offset=o)
    if ag==0:
     for j in cutlass.range_constexpr(1):
      _ax(pb+((i+j)*_e+wi)*4,ps[j])
   cute.arch.barrier(barrier_id=1+gi,number_of_threads=_e*32)
   F.fill(0.0)
   for i2 in cutlass.range(n//2,unroll=1):
    i=2*i2
    am=[]
    V=[]
    for j in cutlass.range_constexpr(2):
     an=Float32(0.0)
     for k in cutlass.range_constexpr(_e):
      an=an+_bu(_B(pb+((i+j)*_e+k)*4))
     am.append(_bu(_B(aQ+(st*_a+i+j)*4))*_fa(an*Float32(1.0/_o)+eps))
     I=aq+i+j
     V.append(O+cutlass.select_(I>=_V,I-_V,I)*(_o*2)+gt*16)
    for j in cutlass.range_constexpr(2):
     for c in cutlass.range_constexpr(_dE):
      q=_A(V[j]+c*_e*512)
      for k in cutlass.range_constexpr(4):
       lo,hi=_bA(q[k])
       F[8*c+2*k]=F[8*c+2*k]+lo*w[8*c+2*k]*am[j]
       F[8*c+2*k+1]=F[8*c+2*k+1]+hi*w[8*c+2*k+1]*am[j]
   if n%2==1:
    i=n-1
    am=[]
    V=[]
    for j in cutlass.range_constexpr(1):
     an=Float32(0.0)
     for k in cutlass.range_constexpr(_e):
      an=an+_bu(_B(pb+((i+j)*_e+k)*4))
     am.append(_bu(_B(aQ+(st*_a+i+j)*4))*_fa(an*Float32(1.0/_o)+eps))
     I=aq+i+j
     V.append(O+cutlass.select_(I>=_V,I-_V,I)*(_o*2)+gt*16)
    for j in cutlass.range_constexpr(1):
     for c in cutlass.range_constexpr(_dE):
      q=_A(V[j]+c*_e*512)
      for k in cutlass.range_constexpr(4):
       lo,hi=_bA(q[k])
       F[8*c+2*k]=F[8*c+2*k]+lo*w[8*c+2*k]*am[j]
       F[8*c+2*k+1]=F[8*c+2*k+1]+hi*w[8*c+2*k+1]*am[j]
   cute.arch.sync_warp()
   if ag==0:
    _J(au+st*8)
   for c in cutlass.range_constexpr(_dE):
    _fb(bo+(Int64(t)*_o+aI[c])*2,_ah(F[8*c],F[8*c+1]),_ah(F[8*c+2],F[8*c+3]),_ah(F[8*c+4],F[8*c+5]),_ah(F[8*c+6],F[8*c+7]))
 if ak==ae-1:
  cute.arch.griddepcontrol_wait()
@cute.jit
def _sY(mY:cute.Tensor,mPair:cute.Tensor,mW:cute.Tensor,mNw:cute.Tensor,mOut:cute.Tensor,eps:Float32,mMeta:cute.Tensor,max_chunks:Int32,n_ctas:Int32,stream):
 _sX(mY,mPair,mW,mNw,mOut,eps,mMeta,max_chunks).launch(grid=(n_ctas,1,1),block=((_l9+1)*32,1,1),stream=stream,use_pdl=True)
def _ur(kernel:str)->str:
 F=_uq.get(kernel)
 return f"--enable-tvm-ffi --ptxas-options '{F}'"if F else"--enable-tvm-ffi"
_uq={"mx_gemm128":"-O2 -regUsageLevel=6"}
def _v32_mx__compile_all():
 fake=cute.runtime.make_fake_tensor
 O=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
 n=cute.sym_int
 I=lambda:fake(Int32,(n(),),stride=(1,),assumed_align=4)
 Q=lambda:fake(Float32,(n(),),stride=(1,),assumed_align=4)
 N=lambda:fake(Uint8,(n(),),stride=(1,),assumed_align=16)
 F=lambda:fake(BFloat16,(n(),_o),stride=(_o,1),assumed_align=16)
 return{"gemm":cute.compile(_uv,_nJ(_o),I(),I(),I(),fake(Int64,(1,),stride=(1,),assumed_align=8),F(),F(),N(),N(),N(),N(),fake(Float32,(_l,),stride=(1,),assumed_align=4),fake(Float32,(_l,),stride=(1,),assumed_align=4),F(),I(),I(),Int32(1),Int32(1),O,_qR,options=_ur("mx_gemm128")),"combine":cute.compile(_sY,F(),I(),Q(),fake(Float32,(_o,),stride=(1,),assumed_align=16),F(),Float32(_ai),I(),Int32(1),Int32(1),O,options=_ur("mx_combine")),}
def _BF(state:dict)->dict:
 F=state["mx"]["w13q"].device
 return{"fns":_v32_mx__compile_all(),"kp":_oN(state),"ls":torch.zeros(1,dtype=torch.int32,device=F),"gbar":torch.zeros(1,dtype=torch.int64,device=F)}
def _yT(x,topk_ids,topk_weights,cs:dict,st:dict):
 m=x.shape[0]
 I=m*_a
 Y=I+_l*_a1
 F=I//_a1+_l
 N=x.device
 V=torch.empty((I,),dtype=torch.int32,device=N)
 Q=torch.empty((_c_+2*F,),dtype=torch.int32,device=N)
 O=torch.empty(((_e+4*(_dZ+_g2))*F,),dtype=torch.int32,device=N)
 xg=torch.empty((Y,_o),dtype=torch.bfloat16,device=N)
 Z=torch.empty((Y,_o),dtype=torch.bfloat16,device=N)
 y=torch.empty((Y,_o),dtype=torch.bfloat16,device=N)
 ag=torch.empty((m,_o),dtype=torch.bfloat16,device=N)
 ae=cs["fns"]
 if _s:
  for t in(Q,O,V):
   t.fill_(0x40000000)
  for t in(xg,Z,y):
   t.view(torch.int16).fill_(-1)
 ae["gemm"](x,topk_ids.reshape(-1),cs["ls"],V,cs["gbar"],xg,Z,cs["kp"][0],cs["kp"][1],cs["kp"][2],st["w2s"],st["gs13"],st["gs2"],y,Q,O,F,_f0)
 ae["combine"](y,V,topk_weights.reshape(-1),st["norm_w"],ag,_ai,Q,F,_f0*_b*_b)
 return ag
def _DI(data:_e9,state:dict)->torch.Tensor:
 return _yT(data["hidden_states"],data["topk_ids"],data["topk_weights"],state["v32"],state["mx"])
_ko=0
def _AB(data:_e9,state:dict)->torch.Tensor:
 return _vG(data,state,_ko)
def _g16_d16_compile_all():
 _ld(_ko)
_ko=_ko|2
_f7=0
def _AC(data:_e9,state:dict)->torch.Tensor:
 return _vO(data,state,_f7)
def _g16_d32_compile_all():
 _lh(_f7)
_f7=_f7|1
_nz=_gt+2*_bB+2
@cute.jit
def _Cm(addr:Int64):
 cute.arch.inline_ptx("{{\n\t.reg .pred p;\n\t.reg .b32 v;\n\tRPW:\n\tld.acquire.gpu.global.u32 v, [{$r0}];\n\t""setp.ge.u32 p, v, 128;\n\t@p bra RPD;\n\tnanosleep.u32 64;\n\tbra RPW;\n\tRPD:\n\t}}",read_only_args=[addr])
def _ho(q,chunk=8192):
 r,p,s=_rY.long()[:,None],_vw.long()[:,None],torch.arange(4)[:,None]
 N=torch.empty(1024,dtype=torch.long)
 N[(r*64+16*s+p).reshape(-1)]=torch.arange(1024)
 V=N[(r*64+16*((p%8)//2)+4*s+p%2+2*(p//8)).reshape(-1)]
 pos=torch.tensor(_iN).view(8,4)
 I=lambda c:(c//8*32)[:,None]+pos[c%8]
 F=torch.empty(4096,dtype=torch.long)
 F[I(torch.arange(1024))]=I(V)
 F,Q=F.to(q.device),torch.arange(32,dtype=torch.int32,device=q.device)
 w=q.view(torch.int32).view(-1,128)
 O=torch.empty_like(w)
 for u in range(0,w.shape[0],chunk):
  O[u:u+chunk]=((w[u:u+chunk,:,None]>>Q&1).view(-1,4096)[:,F].view(-1,128,32)<<Q).sum(-1).int()
 return O.view(torch.uint8).view(-1)
def _Ci():
 return"{.reg .b32 v0, v1, v2, v3, t0, t1;"+_da("").split("{sh, sh};")[1].replace("sg8","$6").replace("sg;","$5;")
@dsl_user_op
def _D8(q,sg,sg8,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*4),[_i(q,Int32),_i(sg,Int32),_i(sg8,Int32)],_Ci(),"=r,=r,=r,=r,r,r,r")
 return _au(F,Int32,4)
@dsl_user_op
def _Cj(s,sel,mul,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*2),[_i(s,Int32),_i(sel,Int32),_i(mul,Int32)],"{.reg .b32 t;.reg .b16 l,h;prmt.b32 t,$2,0,$3;mad.lo.u32 t,t,$4,0x76807680;mov.b32 {l,h},t;""mov.b32 $0,{l,l};mov.b32 $1,{h,h};}","=r,=r,r,r,r")
 return _au(F,Int32,2)
@cute.jit
def _zD(acc:cute.Tensor,wv:cute.Tensor,sv:cute.Tensor,xs:Int32,lane:Int32,mul:Int32,MB:cutlass.Constexpr,NTA:cutlass.Constexpr,XS:cutlass.Constexpr):
 q=lane&3
 g=lane>>2
 Z=Int32(0x4140)+(q&1)*Int32(0x0202)
 O=[]
 for I in cutlass.range_constexpr(MB):
  O.append(_Cj(cutlass.select_(q>=2,sv[I*2+1],sv[I*2]),Z,mul))
 for Y in cutlass.range_constexpr(2):
  a=[]
  for h in cutlass.range_constexpr(2):
   a.append([_D8(wv[I*4+Y*2+h],O[I][0],O[I][1])for I in range(MB)])
  for N in cutlass.range_constexpr(0,NTA,2):
   b=[]
   for u in cutlass.range_constexpr(2):
    if const_expr(N+u<NTA):
     b.append(_c4(xs+((N+u)*8+g)*XS+q*32+Y*16))
   for h in cutlass.range_constexpr(2):
    for u in cutlass.range_constexpr(2):
     if const_expr(N+u<NTA):
      for I in cutlass.range_constexpr(MB):
       F=(I*NTA+N+u)*4
       d=_rg(a[h][I],b[u][2*h],b[u][2*h+1],[acc[F],acc[F+1],acc[F+2],acc[F+3]])
       for r in cutlass.range_constexpr(4):
        acc[F+r]=d[r]
_f7=_f7|4
def _AG():
 m=torch.arange(64)
 s,p=m//16,m%16
 return 16*((p%8)//2)+4*s+(p%2)+2*(p//8)
def _oN(state):
 if"mx_kp"not in state:
  I=state["mx"]
  F=_AG().to(I["w13q"].device)
  N=I["w13q"].view(_l,_bD,-1,64,64)[:,:,:,F].reshape(-1).contiguous()
  O=I["w13s"].view(_l,_bD,-1,64,8)[:,:,:,F].reshape(-1).contiguous()
  state["mx_kp"]=(_ho(N),O,_ho(I["w2q"]))
  del N
 return state["mx_kp"]
@dsl_user_op
def _aW(sel:Int32,off:Int32,mul:Int32,addr:Int32,*,loc=None,ip=None):
 w=_B(addr+off)
 s=Int32(_r(_MT.i32(),[_i(w,Int32),_i(sel,Int32),_i(mul,Int32)],"{\n\t.reg .b32 t;\n\tprmt.b32 t, $1, 0, $2;\n\tmad.lo.u32 $0, t, $3, 0x76807680;\n\t}","=r,r,r,r"))
 return s,s
def _AF():
 p=_da("0x4140")
 for o,n in(("prmt.b32 s, $5, 0, 0x4140;\n\t",""),("mad.lo.u32 s, s, $6, 0x76807680;\n\t",""),("mov.b32 {sl, sh}, s;","mov.b32 {sl, sh}, $5;")):
  assert p.count(o)==1,o
  p=p.replace(o,n)
 return p
@dsl_user_op
def _ce(q:Int32,s:Int32,mul:Int32,high:cutlass.Constexpr,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.i32()]*4),[_i(q,Int32),_i(s,Int32)],_AF(),"=r,=r,=r,=r,r,r")
 return _au(F,Int32,4)
@cute.jit
def _pr(mX:cute.Tensor,row:Int32,ct:Int32,dst:cute.Tensor):
 F=_g(mX[row,None])
 N=cute.recast_tensor(dst,Uint32)
 for i in cutlass.range_constexpr(2):
  c=ct+256*i
  I=(c//8)*64+4*((c%8)//2)+2*(c%2)
  for w in cutlass.range_constexpr(4):
   N[4*i+w]=Uint32(_bP(F+Int64(I+16*w)*2))
_c=128
_lF=200
_rc=208
_lE=216
_m4=_gm+_fB
_zF=_cT
_oM=_cT+1024
_zE=5*256
@cute.jit
def _DE(addr:Int64,a:Float32,b:Float32,c:Float32,d:Float32):
 cute.arch.inline_ptx("st.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@dsl_user_op
def _sb(addr:Int32,pred:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_MT.i32()]*4),[_i(addr,Int32),_i(pred,Int32)],"{ .reg .pred q; setp.ne.u32 q, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; ""@q ld.shared.v4.u32 {$0, $1, $2, $3}, [$4]; }","=r,=r,=r,=r,r,r",side_effects=True)
 return _au(F,Int32,4)
@cute.jit
def _rd(addr:Int64,need:Int32):
 n=Int32(0)
 while _ez(addr)<need:
  _bK(Int32(20))
  n=n+1
  if n>(1<<22):
   cute.arch.inline_ptx("trap;",read_only_args=[n])
@cute.jit
def _ub(sb:Int32,slot:Int32,ph:Int32,uw:Int64,ut:Int64,upmax:Int32,ucta:Int32):
 if ucta<_c:
  O=sb+_s+8*_aP
  s=slot
  p=ph
  F=Int32(0)
  for j in cutlass.range_constexpr(3):
   _h(O+8*s,p^1)
   F=F|(s<<(8*j))
   s=s+1
   if s==_aP:
    s=Int32(0)
    p=p^1
  _x(sb+_rc,F)
  I=sb+_lF
  Z=cutlass.min(upmax,Int32(_w))*8
  _ac(I,Int32(3*16384)+Z)
  N=sb+_ej
  for j in cutlass.range_constexpr(3):
   Q=uw+Int64(ucta)*32768+16384*j
   if const_expr(j==2):
    Q=uw+Int64(1024*4096)+Int64(ucta)*16384
   _a3(N+((F>>(8*j))&0xFF)*_av,Q,Int32(16384),I)
  _a3(N+(F&0xFF)*_av+16384,ut+Int64(ucta*upmax)*8,Z,I)
@cute.jit
def _Bj(sb:Int32,tid:Int32,warp:Int32,lane:Int32,pm:Int32,y:Int64,nwv,mDbg:cute.Tensor):
 v=cute.make_rmem_tensor((64,),Float32)
 v.fill(0.0)
 for k in cutlass.range_constexpr(8):
  if((pm>>k)&1)!=0:
   for c in cutlass.range_constexpr(2):
    q=_jJ(y+(Int64(k)*4096+4*tid+2048*c)*4)
    for i in cutlass.range_constexpr(4):
     v[8*k+4*c+i]=q[i]
 t=[]
 for k in cutlass.range_constexpr(8):
  ss=Float32(0.0)
  for c in cutlass.range_constexpr(2):
   for i in cutlass.range_constexpr(4):
    u=v[8*k+4*c+i]*nwv[c][i]
    ss=ss+u*u
  t.append(ss)
 for h in cutlass.range_constexpr(3):
  n=len(t)//2
  up=((lane>>(4-h))&1)!=0
  t=[cutlass.select_(up,t[n+j],t[j])+_f(cutlass.select_(up,t[j],t[n+j]),Int32(16>>h))for j in range(n)]
 w=t[0]+_f(t[0],Int32(2))
 w=w+_f(w,Int32(1))
 if(lane&3)==0:
  _ax(sb+_a2+(warp*8+(lane>>2))*4,w)
 cute.arch.barrier(barrier_id=1,number_of_threads=_cG)
 Z=lane%8
 Y=_aa(sb+_jI+(_n(sb+_a0+Z*4)&31)*4)
 N=Float32(0.0)
 for w in cutlass.range_constexpr(_k):
  N=N+_aa(sb+_a2+(w*8+Z)*4)
 ah=(_aa(sb+_aM+Z*4)*Y*_fa(N*Y*Y*(1.0/4096)+Float32(_ai)))
 F=cute.make_rmem_tensor((8,),Float32)
 F.fill(0.0)
 for k in cutlass.range_constexpr(8):
  sc=_Z(ah,Int32(k))
  for c in cutlass.range_constexpr(2):
   for i in cutlass.range_constexpr(4):
    F[4*c+i]=F[4*c+i]+v[8*k+4*c+i]*(sc*nwv[c][i])
 for c in cutlass.range_constexpr(2):
  a=sb+_m4+(4*tid+2048*c)*2
  _x(a,_v(F[4*c],F[4*c+1]))
  _x(a+4,_v(F[4*c+2],F[4*c+3]))
@cute.jit
def _Ck(sb:Int32,tid:Int32,warp:Int32,lane:Int32,cta:Int32,ut:Int64,upmax:Int32,ub4:Int32,mDbg:cute.Tensor)->Float32:
 _h(sb+_lF,Int32(0))
 Z=_n(sb+_rc)
 N=sb+_ej
 g=lane>>2
 t=lane&3
 lo=N+((Z>>(8*(warp>>3)))&0xFF)*_av+(warp&7)*2048+lane*16
 co=N+((Z>>16)&0xFF)*_av+warp*1024+lane*8
 xs=sb+_m4+warp*512+g*128+t*32
 m7=Int32(0x07070707)
 m8=Int32(-2139062144)
 x0=cutlass.select_(g<2,Int32(1),Int32(0))
 F=[[Float32(0.0)]*4,[Float32(0.0)]*4]
 for i in cutlass.range_constexpr(2):
  V=[]
  for h in cutlass.range_constexpr(2):
   lw=_A(lo+(2*i+h)*512)
   cw=_dp(co+(2*i+h)*256)
   p=[]
   for e in cutlass.range_constexpr(2):
    c=cw[e]
    ha=((c&m7)+ub4)|((c<<4)&m8)
    hb=(((c>>4)&m7)+ub4)|(c&m8)
    p+=[_dT(lw[2*e],ha,Int32(0x5140)),_dT(lw[2*e],ha,Int32(0x7362)),_dT(lw[2*e+1],hb,Int32(0x5140)),_dT(lw[2*e+1],hb,Int32(0x7362))]
   V.append(p)
  xv=list(_sb(xs+i*256,x0))+list(_sb(xs+i*256+16,x0))
  for j in cutlass.range_constexpr(4):
   F[j//2]=list(_c8([V[0][2*j],V[1][2*j],V[0][2*j+1],V[1][2*j+1]],xv[2*j],xv[2*j+1],F[j//2]))
 Q=sb+_zF+256
 if t==0:
  _ax(Q+(warp*8+g)*4,(F[0][0]+F[1][0])+(F[0][3]+F[1][3]))
 if warp==_k-1:
  ec=cute.make_rmem_tensor((8,),Float32)
  ec.fill(0.0)
  tb=ut+Int64(cta*upmax*2)*4
  Y=N+(Z&0xFF)*_av+16384
  aA=cutlass.min(upmax,Int32(_w))
  ap=_n(Y)
  bq=ub4&0xFF
  for i in cutlass.range(1+lane,ap+1,32,unroll=1):
   O=Int32(0)
   I=Int32(0)
   if i<aA:
    O=_n(Y+8*i)
    I=_n(Y+8*i+4)
   else:
    O=_ge(tb+Int64(2*i)*4)
    I=_ge(tb+Int64(2*i+1)*4)
   hi=(I>>8)&0xFF
   aq=cutlass.select_((hi&0x7F)<bq,(hi&0x80)|bq,(hi&0x80)|(bq+7))
   ag=_bu(I<<16)-_bu(((aq<<8)|(I&0xFF))<<16)
   k=O&0xFFFF
   xw=_n(sb+_m4+(k>>1)*4)
   xk=_bu(((xw>>(16*(k&1)))&0xFFFF)<<16)
   cc=xk*ag
   rl=O>>16
   for r in cutlass.range_constexpr(8):
    ec[r]=ec[r]+cutlass.select_(rl==r,cc,Float32(0.0))
  for r in cutlass.range_constexpr(8):
   v=ec[r]
   for m in cutlass.range_constexpr(5):
    v=v+_f(v,Int32(16>>m))
   if lane==0:
    _ax(Q+(_k*8+r)*4,v)
 cute.arch.barrier(barrier_id=1,number_of_threads=_cG)
 s=Float32(0.0)
 if tid<8:
  for w in cutlass.range_constexpr(_k):
   s=s+_aa(Q+(w*8+tid)*4)
  s=s+_aa(Q+(_k*8+tid)*4)
 return s
@cute.jit
def _DF(sb:Int32,tid:Int32,warp:Int32,lane:Int32,cta:Int32,per:Int32,pmall:Int32,pbits:Int32,nwv,y:Int64,tk:Int64,ut:Int64,upmax:Int32,ub4:Int32,cw:Int64,pt:Int64,s1:Int64,bw:Int64,o2:Int64,s2o:Int64,mDbg:cute.Tensor):
 pm=pmall&0xFF
 cb=pbits&1
 cute.arch.griddepcontrol_wait()
 I=_bP(cw+Int64(8))
 if tid==0:
  _eR()
  bb=sb+_lE
  _ac(bb,Int32(_zE))
  for q in cutlass.range_constexpr(5):
   ag=s1 if q==0 else bw+Int64((q-1)*_aF*4)
   _a3(sb+_oM+q*256,ag+Int64(32*cta),Int32(32),bb)
   _a3(sb+_oM+q*256+32,ag+Int64(4096+224*cta),Int32(224),bb)
 ak=per*_bZ(pm)
 if tid==0:
  _rd(tk,ak)
 cute.arch.barrier(barrier_id=1,number_of_threads=_cG)
 _Bj(sb,tid,warp,lane,pm,y+Int64(cb)*(_fC*4096*4),nwv,mDbg)
 cute.arch.barrier(barrier_id=1,number_of_threads=_cG)
 fr=_Ck(sb,tid,warp,lane,cta,ut,upmax,ub4,mDbg)
 if warp==0:
  _h(sb+_lE,Int32(0))
  q=sb+_oM+lane*4
  sc=_aa(q)
  ac=_aa(q+256)
  bc=_aa(q+512)
  v=_eQ(fr.to(BFloat16).to(Float32),_aa(q+768)).to(BFloat16).to(Float32)
  sa=_eQ(sc,ac)
  bv=_eQ(bc,v)
  s2=_aa(q+128)
  V=_eQ(s2,_aa(q+384))
  r=[v*v,sa*sa+V*V,sa*bv,bv*bv]
  for m in cutlass.range_constexpr(5):
   for j in cutlass.range_constexpr(4):
    r[j]=r[j]+_f(r[j],Int32(16>>m))
  cp=cw+Int64(I)*4
  if lane==0:
   _DE(pt+Int64(I*_c+cta)*16,r[0],r[1],r[2],r[3])
   _a_(cp,Int32(1))
   _rd(cp,Int32(_c))
  cute.arch.sync_warp()
  for i in cutlass.range_constexpr(4):
   u=_jJ(pt+Int64(I*_c+4*lane+i)*16)
   for j in cutlass.range_constexpr(4):
    r[j]=u[j]if i==0 else r[j]+u[j]
  for m in cutlass.range_constexpr(5):
   for j in cutlass.range_constexpr(4):
    r[j]=r[j]+_f(r[j],Int32(16>>m))
  O=_fa(r[0]*(1.0/_aF)+Float32(_ai))
  Q=_fa((r[1]+O*(2.0*r[2]+O*r[3]))*(1.0/_aF)+Float32(_at))
  n=_d6(sc,ac,bc,v,O)
  F=cutlass.select_(lane<8,8*cta+lane,1016+56*cta+lane)
  _bw(s2o+Int64(F)*4,n)
  _v2(o2+Int64(F)*2,n*Q*_aa(q+1024))
  F=1048+56*cta+lane
  _bw(s2o+Int64(F)*4,V)
  _v2(o2+Int64(F)*2,V*Q*_aa(q+1152))
  if cta==0:
   if lane==0:
    if pm!=0:
     _aU(tk,Int32(0))
     _aU(tk+Int64(_e)*4,1-cb)
    _aU(cw+Int64(1-I)*4,Int32(0))
    _aU(cw+Int64(8),1-I)
   if lane<_a:
    ae=_n(sb+_a0+lane*4)
    if(ae>=0)&(ae<_l):
     _aU(tk+Int64(2*_e+ae)*4,Int32(0))
def _zG(p:torch.Tensor,logits:torch.Tensor,bias:torch.Tensor,ls:torch.Tensor,pnw:torch.Tensor,experts:torch.Tensor,state:dict,g:dict,s1:torch.Tensor):
 O,N,F=state["ab"],state["mx"],state["d1"]
 I=torch.empty((1,_aF),dtype=torch.bfloat16,device=p.device)
 Q=torch.empty((1,_aF),dtype=torch.float32,device=p.device)
 F["fns"]["one"](p.reshape(-1),logits.reshape(-1),bias,ls,pnw,experts.reshape(-1),O["w13"],O["w2"],N["gs13"],N["gs2"],N["norm_w"],F["y"],F["ticket"],g["mo"],F["dbg"],g["uw"],g["ut"],g["cw"],g["pt"],s1.reshape(-1),g["bw"],I.reshape(-1),Q.reshape(-1),g["upmax"],g["ub4"],1,_ai,_at)
 return I,Q
@dsl_user_op
def _AA(a:Int64,*,loc=None,ip=None):
 _r(None,[_i(a,Int64)],"discard.global.L2 [$0], 128;","l",side_effects=True)
_tK=_hS+2*_e*_a+2
def _ud(atom,bar):
 p=router_rz_cnv.get_tma_desc_addr(o_m008_ir.Type.parse('!cute.ptr<!cute_nvgpu.tma_descriptor_tiled, generic, align<64>>'),atom._trait.unpack(tma_bar_ptr=bar))
 return Int64(router_rz_cnv.cast_tma_desc_to_integer(o_m008_ir.IntegerType.get_signless(64),p.value))
@dsl_user_op
def _C5(dst:Int32,desc:Int64,c1:Int32,c2:Int32,bar:Int32,*,loc=None,ip=None):
 _r(None,[_i(dst,Int32),_i(desc,Int64),_i(Int32(0),Int32),_i(c1,Int32),_i(c2,Int32),_i(bar,Int32)],"cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3, $4}], [$5];","r,l,r,r,r,r",side_effects=True)
def _bi():
 cute.arch.inline_ptx("cp.async.commit_group;")
from cutlass import BFloat16,Float16,Float32,Int32,Int64,Uint8
_hH=BK//_a
_at=1e-5
_lI=(None,"key_norope")
def _lJ(HQ,HKV):
 F=HQ+2*HKV
 n=next(n for n in range(1,F+1)if F%n==0 and F//n*_hH<=1024 and F//n*_hH%32==0)
 return n,F//n*_hH
@dsl_user_op
def _dV(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*4),[_i(addr,Int64)],"ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,l",side_effects=True)
 return _au(F,Int32,4)
@dsl_user_op
def _cr(addr:Int64,*,loc=None,ip=None)->Int64:
 return Int64(_r(T.i64(),[_i(addr,Int64)],"ld.global.nc.s64 $0, [$1];","=l,l",side_effects=True))
@dsl_user_op
def _bo(addr:Int64,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(addr,Int64)],"ld.global.nc.f32 $0, [$1];","=f,l",side_effects=True))
@dsl_user_op
def _bc(u:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*2),[_i(u,Int32)],"{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t""mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}","=f,=f,r")
 return _au(F,Float32,2)
@dsl_user_op
def _cQ(v:Int64,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(v,Int64)],"cvt.rn.f32.s64 $0, $1;","=f,l"))
def _aE(op):
 @dsl_user_op
 def f(a:Float32,b:Float32,*,loc=None,ip=None)->Float32:
  return Float32(_r(T.f32(),[_i(a,Float32),_i(b,Float32)],f"{op}.rn.f32 $0, $1, $2;","=f,f,f"))
 return f
_d1=_aE("mul")
_nA=_aE("add")
_tM=_aE("sub")
@dsl_user_op
def _b_(x:Float32,s:Float32,y:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(v,Float32)for v in(x,s,y)],"{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t""fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}","=f,f,f,f"))
@dsl_user_op
def _bm(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(x,Float32)],"rcp.rn.f32 $0, $1;","=f,f"))
@dsl_user_op
def _aQ(lo:Float32,hi:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(lo,Float32),_i(hi,Float32)],"cvt.rn.f16x2.f32 $0, $2, $1;","=r,f,f"))
@dsl_user_op
def _O(a:Float32,b:Float32,c:Float32,d:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(v,Float32)for v in(a,b,c,d)],"{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t""cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}","=r,f,f,f,f"))
@dsl_user_op
def _dq(a:Float32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*2),[_i(a,Float32)],"""{
	.reg .pred %pp_slow, %pp_any, %pp_neg, %pp_flip, %pp_odd, %pp_s2, %pp_c2;
	.reg .b32 %pp_a, %pp_j, %pp_js, %pp_e, %pp_m, %pp_w, %pp_c, %pp_p4, %pp_p5, %pp_p6, %pp_sh, %pp_hi, %pp_lo;
	.reg .b32 %pp_q, %pp_t, %pp_y, %pp_s;
	.reg .f32 %pp_fj, %pp_r, %pp_rs, %pp_z, %pp_cp, %pp_t3, %pp_sp, %pp_a1, %pp_a2;
	.reg .b64 %pp_v;
	.reg .f64 %pp_d;
	mul.rn.f32 %pp_z, $2, 0f3F22F983;
	cvt.rni.s32.f32 %pp_j, %pp_z;
	cvt.rn.f32.s32 %pp_fj, %pp_j;
	fma.rn.f32 %pp_r, %pp_fj, 0fBFC90FDA, $2;
	fma.rn.f32 %pp_r, %pp_fj, 0fB3A22168, %pp_r;
	fma.rn.f32 %pp_r, %pp_fj, 0fA7C234C5, %pp_r;
	abs.f32 %pp_z, $2;
	setp.ge.f32 %pp_slow, %pp_z, 0f47CE4780;
	vote.sync.any.pred %pp_any, %pp_slow, 0xffffffff;
	@!%pp_any bra.uni pp_sincos_poly;
	mov.b32 %pp_a, $2;
	shr.u32 %pp_e, %pp_a, 23;
	shl.b32 %pp_m, %pp_a, 8;
	or.b32 %pp_m, %pp_m, 0x80000000;
	mov.b32 %pp_w, 0x3C439041;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, 0;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xDB629599;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xF534DDC0;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xFC2757D1;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0x4E441529;
	mad.lo.cc.u32 %pp_p4, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xA2F9836E;
	mad.lo.cc.u32 %pp_p5, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_p6, %pp_w, %pp_m, 0;
	and.b32 %pp_sh, %pp_e, 31;
	shf.l.wrap.b32 %pp_hi, %pp_p5, %pp_p6, %pp_sh;
	shf.l.wrap.b32 %pp_lo, %pp_p4, %pp_p5, %pp_sh;
	shr.u32 %pp_q, %pp_hi, 30;
	shf.l.wrap.b32 %pp_y, %pp_lo, %pp_hi, 2;
	shl.b32 %pp_lo, %pp_lo, 2;
	shr.u32 %pp_t, %pp_y, 31;
	add.s32 %pp_q, %pp_t, %pp_q;
	neg.s32 %pp_t, %pp_q;
	setp.lt.s32 %pp_neg, %pp_a, 0;
	selp.b32 %pp_js, %pp_t, %pp_q, %pp_neg;
	xor.b32 %pp_t, %pp_y, %pp_a;
	shr.s32 %pp_s, %pp_y, 31;
	xor.b32 %pp_y, %pp_s, %pp_y;
	xor.b32 %pp_lo, %pp_s, %pp_lo;
	mov.b64 %pp_v, {%pp_lo, %pp_y};
	cvt.rn.f64.s64 %pp_d, %pp_v;
	mul.rn.f64 %pp_d, %pp_d, 0d3BF921FB54442D19;
	cvt.rn.f32.f64 %pp_rs, %pp_d;
	neg.f32 %pp_z, %pp_rs;
	setp.lt.s32 %pp_flip, %pp_t, 0;
	selp.f32 %pp_rs, %pp_z, %pp_rs, %pp_flip;
	selp.f32 %pp_r, %pp_rs, %pp_r, %pp_slow;
	selp.b32 %pp_j, %pp_js, %pp_j, %pp_slow;
pp_sincos_poly:
	mul.rn.f32 %pp_z, %pp_r, %pp_r;
	fma.rn.f32 %pp_cp, %pp_z, 0f37CBAC00, 0fBAB607ED;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3D2AAABB;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0fBEFFFFFF;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3F800000;
	fma.rn.f32 %pp_t3, %pp_z, %pp_r, 0f00000000;
	fma.rn.f32 %pp_sp, %pp_z, 0fB94D4153, 0f3C0885E4;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_z, 0fBE2AAAA8;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_t3, %pp_r;
	and.b32 %pp_t, %pp_j, 1;
	setp.ne.b32 %pp_odd, %pp_t, 0;
	selp.f32 %pp_a1, %pp_cp, %pp_sp, %pp_odd;
	selp.f32 %pp_a2, %pp_sp, %pp_cp, %pp_odd;
	and.b32 %pp_t, %pp_j, 2;
	setp.eq.b32 %pp_s2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a1;
	selp.f32 $0, %pp_a1, %pp_z, %pp_s2;
	add.s32 %pp_t, %pp_j, 1;
	and.b32 %pp_t, %pp_t, 2;
	setp.eq.b32 %pp_c2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a2;
	selp.f32 $1, %pp_a2, %pp_z, %pp_c2;
	}""","=f,=f,f")
 return _au(F,Float32,2)
@cute.jit
def _px(addr:Int64,a:Int32,b:Int32,c:Int32,d:Int32):
 cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@cute.kernel
def _Dc(qkv:cute.Tensor,positions:cute.Tensor,cache_loc:cute.Tensor,k_scale:cute.Tensor,v_scale:cute.Tensor,k_cache:cute.Tensor,v_cache:cute.Tensor,qf:cute.Tensor,theta:Float32,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,ROPE:cutlass.Constexpr,PLANT:cutlass.Constexpr):
 F,_,_=cute.arch.thread_idx()
 au,hb,_=cute.arch.block_idx()
 al,am=_lJ(HQ,HKV)
 if cutlass.const_expr(al>1):
  F=F+hb*am
 cute.arch.griddepcontrol_launch_dependents()
 ag=(2*HQ+2*HKV)*BK
 ak=F%32
 Y=F//_hH
 c=F%_hH
 I=Int64(au)
 w=_dV(_g(qkv)+(I*ag+Int64(F*_a))*2)
 if cutlass.const_expr(ROPE):
  Z=_cr(_g(positions)+I*8)
 ah=_cr(_g(cache_loc)+I*8)*(HKV*BK)
 ks=_bo(_g(k_scale))
 vs=_bo(_g(v_scale))
 if cutlass.const_expr(ROPE):
  Q=_bm(cute.math.pow(theta,Float32(2*ak)*Float32(1.0/BK)))
  aq=_cQ(Z)
 x=[]
 for i in cutlass.range_constexpr(4):
  lo,hi=_bc(w[i])
  x+=[lo,hi]
 ss=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  ss=ss+_f(ss,Int32(_hH>>(m+1)))
 r=_bf(_nA(ss*Float32(1.0/BK),Float32(_at)))
 n=[_d1(v,r)for v in x]
 y=n
 if cutlass.const_expr(ROPE):
  sn,cs=_dq(_d1(aq,Q))
  y=[]
  for j in cutlass.range_constexpr(4):
   s=_Z(sn,c*4+j)
   co=_Z(cs,c*4+j)
   e,o=n[2*j],n[2*j+1]
   y+=[_tM(_d1(e,co),_d1(o,s)),_nA(_d1(e,s),_d1(o,co))]
 aj=n if cutlass.const_expr(PLANT=="key_norope")else y
 if Y<HQ:
  _px(_g(qf)+(I*(HQ*BK)+Int64(F*_a))*2,_aQ(y[0],y[1]),_aQ(y[2],y[3]),_aQ(y[4],y[5]),_aQ(y[6],y[7]))
 else:
  if Y<HQ+HKV:
   rk=_bm(ks)
   q=[_b_(v,ks,rk)for v in aj]
   _al(_g(k_cache)+ah+Int64((Y-HQ)*BK+c*_a),_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7]))
  else:
   rv=_bm(vs)
   q=[_b_(v,vs,rv)for v in x]
   _al(_g(v_cache)+ah+Int64((Y-HQ-HKV)*BK+c*_a),_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7]))
@cute.jit
def _Dd(qkv:cute.Tensor,positions:cute.Tensor,cache_loc:cute.Tensor,k_scale:cute.Tensor,v_scale:cute.Tensor,k_cache:cute.Tensor,v_cache:cute.Tensor,qf:cute.Tensor,theta:Float32,stream,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,ROPE:cutlass.Constexpr,PLANT:cutlass.Constexpr):
 _Dc(qkv,positions,cache_loc,k_scale,v_scale,k_cache,v_cache,qf,theta,HQ,HKV,ROPE,PLANT).launch(grid=(qkv.shape[0],_lJ(HQ,HKV)[0],1),block=(_lJ(HQ,HKV)[1],1,1),stream=stream)
_jP={}
def _Ef(HQ,HKV,ROPE,PLANT=None):
 I=(HQ,HKV,ROPE,PLANT)
 if I not in _jP:
  F=_lJ(HQ,HKV)[1]
  assert F%32==0 and F<=1024,I
  assert ROPE in(0,1)and PLANT in _lI,I
  t,O=cute.sym_int(),cute.sym_int()
  N=(2*HQ+2*HKV)*BK
  def fake(dtype,shape,stride):
   return cute.runtime.make_fake_tensor(dtype,shape,stride=stride,assumed_align=16)
  _jP[I]=cute.compile(_Dd,fake(BFloat16,(t,N),(N,1)),fake(Int64,(t,),(1,)),fake(Int64,(t,),(1,)),fake(Float32,(1,),(1,)),fake(Float32,(1,),(1,)),fake(Uint8,(O,HKV*BK),(HKV*BK,1)),fake(Uint8,(O,HKV*BK),(HKV*BK,1)),fake(Float16,(t,HQ,BK),(HQ*BK,BK,1)),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),HQ,HKV,ROPE,PLANT,options="--enable-tvm-ffi")
 return _jP[I]
from cutlass import Float16,Float32,Int32,Int64,Uint8,const_expr
_cz=BK*_c
_g8={1:3,8:2}
_hN=228*1024
_aY=2048
_ou=BK*4+16
_eG=0x3C003C00
_gS=float("-inf")
_mB={}
_lb=1.2
_vy=2*18*32*4
def _lt(L,WINDOW):
 return 2 if(L==1 and WINDOW==0)else 4
def _lc(L,WINDOW,CHUNK):
 return _lt(L,WINDOW)*2*_cz+(CHUNK+(BK if WINDOW>0 else 0))*4+128
def _cR(L,WINDOW,P):
 return L==1 and WINDOW==0 and P==1
def _mz():
 return _aq*(2*_cz+BK*4+4)+_vy+256
def _gT(L,WINDOW,SPLITS,CHUNK):
 return WINDOW>0 and SPLITS*CHUNK<WINDOW+L-1
def _CN(L,WINDOW,SPLITS,CHUNK,span,P):
 if _cR(L,WINDOW,P):
  return True
 return SPLITS*CHUNK>=span or(_gT(L,WINDOW,SPLITS,CHUNK)and span<=WINDOW+L-1)
def _ws(cfg,page_table_width):
 L,Y,ak=cfg["q_len"],cfg["window"],cfg["page_size"]
 Q,O=cfg["batch"],cfg["num_kv_heads"]//2
 if _cR(L,Y,ak):
  ag=_ad*_aq
  V=min(ag,max(2,-(-int(_lb*ag)//Q)+2))
  return V,_b*BK,(ag,1,1)
 ah=_ad*_g8[L]
 if Y:
  N=Y+L-1
  ae=None
  for c in range(1,-(-N//BK)+1):
   I=c*BK
   Z=[(c,-(-N//I))]
   if N//I>=1 and 0<N%I<BK:
    Z.append((c+0.5,N//I))
   for aj,F in Z:
    if Q*O*F<=ah and(ae is None or aj<ae[0]):
     ae=(aj,F,I)
  _,F,I=ae or(0,1,-(-N//BK)*BK)
  return F,I,(F,Q,O)
 N=page_table_width*ak
 V=max(1,ah//(Q*O))
 I=-(-(-(-N//V))//BK)*BK
 F=-(-N//I)
 return F,I,(F,Q,O)
@dsl_user_op
def _aw(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(addr,Int64)],"ld.global.cg.b32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _dO(addr:Int64,ok:Int32,other:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(addr,Int64),_i(ok,Int32),_i(other,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t""@p ld.global.cg.b32 $0, [$1];\n\t}","=r,l,r,r",side_effects=True))
@dsl_user_op
def _rq(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*2),[_i(addr,Int64)],"ld.global.cg.v2.b32 {$0, $1}, [$2];","=r,=r,l",side_effects=True)
 return _au(F,Int32,2)
@dsl_user_op
def _r0(addr:Int32,v:Int32,ok:Int32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32),_i(v,Int32),_i(ok,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t@p st.shared.b32 [$0], $1;\n\t}","r,r,r",side_effects=True)
@dsl_user_op
def _bx(addr:Int64,a:Float32,b:Float32,c:Float32,d:Float32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int64)]+[_i(v,Float32)for v in(a,b,c,d)],"st.global.v4.f32 [$0], {$1, $2, $3, $4};","l,f,f,f,f",side_effects=True)
@dsl_user_op
def _zk(addr:Int64,a:Int32,b:Int32,c:Int32,d:Int32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int64)]+[_i(v,Int32)for v in(a,b,c,d)],"st.global.v4.b32 [$0], {$1, $2, $3, $4};","l,r,r,r,r",side_effects=True)
@dsl_user_op
def _b3(addr:Int32,a:Float32,b:Float32,c:Float32,d:Float32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32)]+[_i(v,Float32)for v in(a,b,c,d)],"st.shared.v4.f32 [$0], {$1, $2, $3, $4};","r,f,f,f,f",side_effects=True)
@dsl_user_op
def _U(p:Int32,a:Int32,b:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(p,Int32),_i(a,Int32),_i(b,Int32)],"{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}","=r,r,r,r"))
@dsl_user_op
def _bj(ok:Int32,v:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(ok,Int32),_i(v,Float32)],"{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}","=f,r,f"))
@dsl_user_op
def _o9(x:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(x,Int32)],"mov.b32 $0, $1;","=r,r"))
@dsl_user_op
def _N(a:Float32,b:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(a,Float32),_i(b,Float32)],"max.f32 $0, $1, $2;","=f,f,f"))
@dsl_user_op
def _ie(a:Float32,b:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(a,Float32),_i(b,Float32)],"min.f32 $0, $1, $2;","=f,f,f"))
@dsl_user_op
def _ay(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(x,Float32)],"ex2.approx.ftz.f32 $0, $1;","=f,f"))
@dsl_user_op
def _W(m:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(m,Float32)],"{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}","=f,f"))
@dsl_user_op
def _aC(x:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(x,Float32)],"{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t""vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}","=r,f",side_effects=True))
@dsl_user_op
def _B5(s0:Float32,s1:Float32,sl2:Float32,neg_m:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(v,Float32)for v in(s0,s1,sl2,neg_m)],"{\n\t.reg .f32 a, b;\n\tfma.rn.f32 a, $1, $3, $4;\n\tfma.rn.f32 b, $2, $3, $4;\n\t""ex2.approx.ftz.f32 a, a;\n\tex2.approx.ftz.f32 b, b;\n\tcvt.rn.f16x2.f32 $0, b, a;\n\t}","=r,f,f,f,f"))
@dsl_user_op
def _bE(x:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*2),[_i(x,Int32)],"{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.rn.f16x2.e4m3x2 $0, l;\n\t""cvt.rn.f16x2.e4m3x2 $1, h;\n\t}","=r,=r,r")
 return _au(F,Int32,2)
@dsl_user_op
def _a7(a:Int32,b:Int32,sel:int,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(a,Int32),_i(b,Int32)],f"prmt.b32 $0, $1, $2, {sel:#x};","=r,r,r"))
@dsl_user_op
def _bh(a,b0:Int32,b1:Int32,c,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*4),[_i(v,Int32)for v in a]+[_i(b0,Int32),_i(b1,Int32)]+[_i(v,Float32)for v in c],"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, ""{$10, $11, $12, $13};","=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
 return _au(F,Float32,4)
@cute.jit
def _Ao(dst:Int32,src:Int64,size:Int32):
 cute.arch.inline_ptx("cp.async.ca.shared.global [{$r0}], [{$r1}], 4, {$r2};",read_only_args=[dst,src,size])
@cute.jit
def _vz(tile:Int32,ring:Int32,srows:Int32,kc:Int64,vc:Int64,pair:Int32,tid:Int32,HKV:cutlass.Constexpr,STAGES:cutlass.Constexpr):
 Z=ring+(tile&(STAGES-1))*(2*_cz)
 V=tid&7
 I=tid>>3
 F=Z+I*_c+((V^(I&7))<<4)
 for i in cutlass.range_constexpr(4):
  O=_n(srows+(tile*BK+I+16*i)*4)
  N=_U(Int32(O>=0),Int32(16),Int32(0))
  Q=Int64(cutlass.max(O,Int32(0)))*(HKV*BK)+pair*_c+V*16
  _aZ(F+16*i*_c,kc+Q,N)
  _aZ(F+16*i*_c+_cz,vc+Q,N)
@cute.jit
def _DR(sc:cute.Tensor,key0:Int32,sub:Int32,seq:Int32,c1:Int32,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 Q=1 if const_expr(L==1)else 2
 R=1 if const_expr(L==1)else 2
 for i in cutlass.range_constexpr(Q):
  for r in cutlass.range_constexpr(R):
   j=Int32(0)
   if const_expr(L>1):
    j=2*(2*sub+i)+r
   V=cutlass.min(c1-1,seq+j)
   N=Int32(0)
   if const_expr(WINDOW>0 and L>1):
    N=seq+j-(WINDOW-1)
   for O in cutlass.range_constexpr(4):
    for c in cutlass.range_constexpr(2):
     I=key0+O*8+c
     F=(i*4+O)*4+2*r+c
     sc[F]=_bj(Int32(I<=V)&Int32(I>=N),sc[F])
@cute.jit
def _B6(o:cute.Tensor,ol:cute.Tensor,alpha:cute.Tensor,L:cutlass.Constexpr):
 V=1 if const_expr(L==1)else 2
 R=1 if const_expr(L==1)else 2
 for i in cutlass.range_constexpr(V):
  for r in cutlass.range_constexpr(R):
   F=alpha[i*R+r]
   ol[i*R+r]=ol[i*R+r]*F
   for Y in cutlass.range_constexpr(8):
    for c in cutlass.range_constexpr(2):
     I=((i*8+Y)*R+r)*2+c
     o[I]=o[I]*F
@cute.jit
def _mA(ks:Int32,vs:Int32,key_off:Int32,kabs:Int32,qa:cute.Tensor,o:cute.Tensor,ol:cute.Tensor,mrun:cute.Tensor,sl2:Float32,lane:Int32,h:Int32,sub:Int32,seq:Int32,c1:Int32,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 Q=1 if const_expr(L==1)else 2
 R=1 if const_expr(L==1)else 2
 g=lane>>2
 t=lane&3
 sc=cute.make_rmem_tensor((Q*4*4,),Float32)
 aC=ks+(key_off+(lane&7))*_c+(((h*4+(lane>>3))^(lane&7))<<4)
 for F in cutlass.range_constexpr(4):
  kf=_m8(aC+F*8*_c)
  for m in cutlass.range_constexpr(4):
   b0,b1=_bE(kf[m])
   for i in cutlass.range_constexpr(Q):
    N=(i*4+F)*4
    a=[qa[(i*4+m)*4+e]for e in range(4)]
    if const_expr(m==0):
     c=[Float32(0.0)]*4
    else:
     c=[sc[N+e]for e in range(4)]
    d=_bh(a,b0,b1,c)
    for e in cutlass.range_constexpr(2*R):
     sc[N+e]=d[e]
 t2=2*t
 Z=Int32(kabs+32>cutlass.min(c1,seq+1))
 if const_expr(WINDOW>0 and L>1):
  Z=Z|Int32(kabs<seq+(L-1)-(WINDOW-1))
 for _ in cutlass.range(_o9(Z),unroll=1):
  _DR(sc,kabs+t2,sub,seq,c1,L,WINDOW)
 pr=cute.make_rmem_tensor((Q*4*R,),Int32)
 ah=cute.make_rmem_tensor((Q*R,),Float32)
 V=Float32(1.0)
 for i in cutlass.range_constexpr(Q):
  for r in cutlass.range_constexpr(R):
   O=sc[(i*4)*4+2*r]
   for F in cutlass.range_constexpr(4):
    for c in cutlass.range_constexpr(2):
     if const_expr(F+c>0):
      O=_N(O,sc[(i*4+F)*4+2*r+c])
   O=_N(O,_f(O,Int32(1)))
   O=_N(O,_f(O,Int32(2)))
   al=mrun[i*R+r]
   ak=_N(al,O*sl2)
   am=_W(ak)
   aA=_ay(al-am)
   mrun[i*R+r]=ak
   ah[i*R+r]=aA
   V=_ie(V,aA)
   ay=Float32(0.0)-am
   for F in cutlass.range_constexpr(4):
    N=(i*4+F)*4+2*r
    pr[(i*4+F)*R+r]=_B5(sc[N],sc[N+1],sl2,ay)
 if _aC(V)!=0:
  _B6(o,ol,ah,L)
 for Y in cutlass.range_constexpr(2):
  pa=[]
  for i in cutlass.range_constexpr(Q):
   if const_expr(R==2):
    pa.append([pr[(i*4+2*Y)*2],pr[(i*4+2*Y)*2+1],pr[(i*4+2*Y+1)*2],pr[(i*4+2*Y+1)*2+1]])
    d=_bh(pa[i],Int32(_eG),Int32(_eG),[ol[i*2],ol[i*2],ol[i*2+1],ol[i*2+1]])
    ol[i*2]=d[0]
    ol[i*2+1]=d[2]
   else:
    pa.append([pr[2*Y],Int32(0),pr[2*Y+1],Int32(0)])
    d=_bh(pa[i],Int32(_eG),Int32(_eG),[ol[0],ol[0],Float32(0.0),Float32(0.0)])
    ol[0]=d[0]
  aF=vs+(key_off+16*Y+t2)*_c+(g&3)*4
  for dg in cutlass.range_constexpr(2):
   aw=h*4+dg*2+(g>>2)
   w=[]
   for q in cutlass.range_constexpr(4):
    dk=(q&1)+8*(q>>1)
    w.append(_n(aF+dk*_c+((aw^(t2+(q&1)))<<4)))
   t0=_a7(w[0],w[1],0x5140)
   t1=_a7(w[0],w[1],0x7362)
   t3=_a7(w[2],w[3],0x5140)
   t4=_a7(w[2],w[3],0x7362)
   x=[_a7(t0,t3,0x5410),_a7(t0,t3,0x7632),_a7(t1,t4,0x5410),_a7(t1,t4,0x7632)]
   for e in cutlass.range_constexpr(4):
    b0,b1=_bE(x[e])
    F=dg*4+e
    for i in cutlass.range_constexpr(Q):
     if const_expr(R==2):
      c=[o[((i*8+F)*2)*2],o[((i*8+F)*2)*2+1],o[((i*8+F)*2+1)*2],o[((i*8+F)*2+1)*2+1]]
      d=_bh(pa[i],b0,b1,c)
      o[((i*8+F)*2)*2]=d[0]
      o[((i*8+F)*2)*2+1]=d[1]
      o[((i*8+F)*2+1)*2]=d[2]
      o[((i*8+F)*2+1)*2+1]=d[3]
     else:
      d=_bh(pa[i],b0,b1,[o[F*2],o[F*2+1],Float32(0.0),Float32(0.0)])
      o[F*2]=d[0]
      o[F*2+1]=d[1]
@cute.jit
def _f8(mM:cute.Tensor,mL:cute.Tensor,row:Int32,m:Float32,l:Float32):
 _bw(mM.iterator.toint()+Int64(row)*4,m)
 _bw(mL.iterator.toint()+Int64(row)*4,l)
@cute.jit
def _vA(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,o:cute.Tensor,mrun:cute.Tensor,ol:cute.Tensor,row0:Int32,lane:Int32,sub:Int32,L:cutlass.Constexpr):
 Y=1 if const_expr(L==1)else 2
 R=1 if const_expr(L==1)else 2
 g=lane>>2
 t=lane&3
 for i in cutlass.range_constexpr(Y):
  for r in cutlass.range_constexpr(R):
   F=row0+g
   if const_expr(L>1):
    F=row0+16*(2*sub+i)+8*r+g
   I=mO.iterator.toint()+Int64(F)*(BK*4)+t*32
   for c in cutlass.range_constexpr(2):
    for q in cutlass.range_constexpr(2):
     v=[o[((i*8+4*q+e)*R+r)*2+c]for e in range(4)]
     _bx(I+(4*c+32*q)*4,v[0],v[1],v[2],v[3])
   if t==0:
    _f8(mM,mL,F,mrun[i*R+r],ol[i*R+r])
@cute.jit
def _zl(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,o:cute.Tensor,mrun:cute.Tensor,ol:cute.Tensor,row0:Int32,lane:Int32,sub:Int32,xs:Int32):
 g=lane>>2
 t=lane&3
 for i in cutlass.range_constexpr(2):
  for r in cutlass.range_constexpr(2):
   F=16*i+8*r+g
   for c in cutlass.range_constexpr(2):
    for q in cutlass.range_constexpr(2):
     v=[o[((i*8+4*q+e)*2+r)*2+c]for e in range(4)]
     _b3(xs+F*_ou+(8*t+4*c+32*q)*4,v[0],v[1],v[2],v[3])
   if t==0:
    _f8(mM,mL,row0+32*sub+F,mrun[i*2+r],ol[i*2+r])
 _hI()
 I=mO.iterator.toint()+Int64(row0+32*sub)*(BK*4)
 for j in cutlass.range_constexpr(16):
  F=2*j+(lane>>4)
  x=_c4(xs+F*_ou+(lane&15)*16)
  _zk(I+F*(BK*4)+(lane&15)*16,x[0],x[1],x[2],x[3])
@cute.jit
def _rp(o:cute.Tensor,mrun:cute.Tensor,ol:cute.Tensor,xo:Int32):
 for k in cutlass.range_constexpr(16):
  _ax(xo+k*128,o[k])
 _ax(xo+16*128,mrun[0])
 _ax(xo+17*128,ol[0])
@cute.jit
def _rr(o:cute.Tensor,mrun:cute.Tensor,ol:cute.Tensor,xo:Int32):
 Q=_aa(xo+16*128)
 Y=_aa(xo+17*128)
 F=_N(mrun[0],Q)
 I=_W(F)
 N=_ay(mrun[0]-I)
 O=_ay(Q-I)
 for k in cutlass.range_constexpr(16):
  o[k]=o[k]*N+_aa(xo+k*128)*O
 ol[0]=ol[0]*N+Y*O
 mrun[0]=F
@cute.jit
def _Dy(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,ring:Int32,srows:Int32,b:Int32,pair:Int32,split:Int32,tid:Int32,seq:Int32,c0:Int32,c1:Int32,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,STAGES:cutlass.Constexpr):
 V=1 if const_expr(L==1)else 2
 R=1 if const_expr(L==1)else 2
 M=L*_a
 ae=tid>>5
 F=tid&31
 g=F>>2
 t=F&3
 h=ae&1
 N=ae>>1
 au=pair*2+h
 O=(c1-c0+BK-1)//BK
 pt=mPT.iterator.toint()+Int64(b)*Int64(mPT.shape[1])*4
 ah=O*BK
 for ak in cutlass.range(0,ah,_c*_k,unroll=1):
  Z=[]
  for u in cutlass.range_constexpr(_k):
   ag=c0+ak+u*_c+tid
   ok=Int32(ag<c1)
   if const_expr(P==1):
    Z.append(_dO(pt+Int64(ag)*4,ok,Int32(-1)))
   else:
    az=_dO(pt+Int64(ag//P)*4,ok,Int32(-1))
    Z.append(_U(ok,az*P+ag%P,Int32(-1)))
  for u in cutlass.range_constexpr(_k):
   i=ak+u*_c+tid
   _r0(srows+i*4,Z[u],Int32(i<ah))
 an=scale_log2*_aB(mKs.iterator.toint())
 cute.arch.griddepcontrol_wait()
 Y=cute.make_rmem_tensor((V*16,),Int32)
 for i in cutlass.range_constexpr(V):
  for r in cutlass.range_constexpr(R):
   j=Int32(0)
   if const_expr(L>1):
    j=2*(2*N+i)+r
   aE=mQ.iterator.toint()+((Int64(b*L+j)*HQ+au*_a+g)*BK+4*t)*2
   for m in cutlass.range_constexpr(4):
    x,y=_rq(aE+32*m)
    Y[(i*4+m)*4+r]=x
    Y[(i*4+m)*4+2+r]=y
  if const_expr(R==1):
   for m in cutlass.range_constexpr(4):
    Y[(i*4+m)*4+1]=Int32(0)
    Y[(i*4+m)*4+3]=Int32(0)
 o=cute.make_rmem_tensor((V*8*R*2,),Float32)
 Q=cute.make_rmem_tensor((V*R,),Float32)
 I=cute.make_rmem_tensor((V*R,),Float32)
 for k in cutlass.range_constexpr(V*8*R*2):
  o[k]=Float32(0.0)
 for k in cutlass.range_constexpr(V*R):
  Q[k]=Float32(0.0)
  I[k]=Float32(_gS)
 kc=mK.iterator.toint()
 vc=mV.iterator.toint()
 cute.arch.barrier()
 for s in cutlass.range_constexpr(STAGES-1):
  if s<O:
   _vz(Int32(s),ring,srows,kc,vc,pair,tid,HKV,STAGES)
  _bi()
 for it in cutlass.range(O,unroll=1):
  _by(STAGES-2)
  cute.arch.barrier()
  if it+(STAGES-1)<O:
   _vz(it+(STAGES-1),ring,srows,kc,vc,pair,tid,HKV,STAGES)
  _bi()
  ks=ring+(it&(STAGES-1))*(2*_cz)
  kt=c0+it*BK
  if const_expr(L==1):
   if kt+N*32<c1:
    _mA(ks,ks+_cz,N*32,kt+N*32,Y,o,Q,I,an,F,h,N,seq,c1,L,WINDOW)
  else:
   _mA(ks,ks+_cz,Int32(0),kt,Y,o,Q,I,an,F,h,N,seq,c1,L,WINDOW)
   if kt+32<c1:
    _mA(ks,ks+_cz,Int32(32),kt+32,Y,o,Q,I,an,F,h,N,seq,c1,L,WINDOW)
 _by(0)
 cute.arch.barrier()
 am=((b*HKV+au)*SPLITS+split)*M
 if const_expr(L==1):
  xo=ring+h*(18*32*4)+F*4
  if N==1:
   _rp(o,I,Q,xo)
  cute.arch.barrier()
  if N==0:
   _rr(o,I,Q,xo)
   _vA(mO,mM,mL,o,I,Q,am,F,N,L)
 else:
  _zl(mO,mM,mL,o,I,Q,am,F,N,ring+ae*(32*_ou))
@cute.jit
def _Dx(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,head0:Int32,split:Int32,tid:Int32,L:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 M=L*_a
 F=Float32(0.0)
 for Q in cutlass.range_constexpr(2):
  I=((head0+Q)*SPLITS+split)*M
  N=mO.iterator.toint()+Int64(I)*(BK*4)
  for k in cutlass.range_constexpr(M*BK//4//_c):
   _bx(N+(k*_c+tid)*16,F,F,F,F)
  if tid<M:
   _f8(mM,mL,I+tid,Float32(_gS),F)
@cute.kernel
def _CO(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 I=_lt(L,WINDOW)
 ae,_,_=cute.arch.thread_idx()
 F,b,O=cute.arch.block_idx()
 cute.arch.griddepcontrol_launch_dependents()
 Q=cutlass.memory.SmemAllocator()
 ah=Q.allocate_array(Uint8,num_elems=I*2*_cz,byte_alignment=128).toint()
 V=Q.allocate_array(Int32,num_elems=CHUNK+(BK if WINDOW>0 else 0),byte_alignment=16).toint()
 n=_aw(mLen.iterator.toint()+Int64(b)*4)
 Z=n-L
 Y=Int32(0)
 if const_expr(WINDOW>0):
  Y=cutlass.max(Z-(WINDOW-1),Int32(0))
 c0=Y+F*CHUNK
 N=c0+CHUNK
 if const_expr(_gT(L,WINDOW,SPLITS,CHUNK)):
  N=N+_U(Int32(F==SPLITS-1),Int32(BK),Int32(0))
 if c0<n:
  _Dy(mQ,mK,mV,mPT,mKs,mO,mM,mL,scale_log2,ah,V,b,O,F,ae,Z,c0,cutlass.min(n,N),L,WINDOW,P,HQ,HKV,SPLITS,I)
 else:
  _Dx(mO,mM,mL,b*HKV+O*2,F,ae,L,SPLITS)
@cute.jit
def _s1(qa:cute.Tensor,mQ:cute.Tensor,b:Int32,kvh:Int32,g:Int32,t:Int32,HQ:cutlass.Constexpr):
 I=mQ.iterator.toint()+((Int64(b)*HQ+kvh*_a+g)*BK+4*t)*2
 for m in cutlass.range_constexpr(4):
  x,y=_rq(I+32*m)
  qa[m*4]=x
  qa[m*4+2]=y
  qa[m*4+1]=Int32(0)
  qa[m*4+3]=Int32(0)
@cute.jit
def _es(pts:Int32,ptv:Int32,pt0:Int64,width:Int32,b:Int32,key0:Int32,n:Int32,tid:Int32):
 if tid==0:
  _x(ptv,n-key0)
 if tid<BK:
  _Ao(pts+tid*4,pt0+(Int64(b)*Int64(width)+Int64(cutlass.min(key0+tid,n-1)))*4,_U(Int32(key0+tid<n),Int32(4),Int32(0)))
@cute.jit
def _rZ(st:Int32,pts:Int32,valid:Int32,kc:Int64,vc:Int64,tid:Int32):
 Q=tid&7
 F=tid>>3
 I=st+F*_c+((Q^(F&7))<<4)
 for i in cutlass.range_constexpr(4):
  V=_n(pts+(F+16*i)*4)
  N=_U(Int32(F+16*i<valid),Int32(16),Int32(0))
  O=Int64(cutlass.max(V,Int32(0)))*(2*BK)+Q*16
  _aZ(I+16*i*_c,kc+O,N)
  _aZ(I+16*i*_c+_cz,vc+O,N)
@cute.kernel
def _zi(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,HQ:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 F=_aq
 V,_,_=cute.arch.thread_idx()
 c,_,_=cute.arch.block_idx()
 aL,_,_=cute.arch.grid_dim()
 cute.arch.griddepcontrol_launch_dependents()
 aw=cutlass.memory.SmemAllocator()
 aD=aw.allocate_array(Uint8,num_elems=F*2*_cz,byte_alignment=128).toint()
 az=aw.allocate_array(Int32,num_elems=F*BK,byte_alignment=16).toint()
 aA=aw.allocate_array(Int32,num_elems=F,byte_alignment=16).toint()
 xs=aw.allocate_array(Uint8,num_elems=_vy,byte_alignment=16).toint()
 aQ=V>>5
 I=V&31
 g=I>>2
 t=I&3
 h=aQ&1
 am=aQ>>1
 nb=mLen.shape[0]
 Y=mLen.iterator.toint()
 ak=Int32(0)
 ag=Int32(0)
 for Z in cutlass.range(0,nb,32,unroll=1):
  tl=_dO(Y+Int64(Z+I)*4,Int32(Z+I<nb),Int32(0))
  tl=(tl+(BK-1))//BK
  s_=tl
  m_=tl
  for k in cutlass.range_constexpr(5):
   s_=s_+_b8(s_,Int32(1<<k))
   m_=cutlass.max(m_,_b8(m_,Int32(1<<k)))
  ak=ak+s_
  ag=cutlass.max(ag,m_)
 w=cutlass.max((ak+aL-1)//aL,Int32(CHUNK//BK))
 w=cutlass.max(w,(ag+(SPLITS-2))//(SPLITS-1))
 g0=c*w
 g1=cutlass.min(g0+w,ak)
 if g0<g1:
  b=Int32(0)
  tb=Int32(0)
  cb=Int32(0)
  for Z in cutlass.range(0,nb,32,unroll=1):
   tl=_dO(Y+Int64(Z+I)*4,Int32(Z+I<nb),Int32(0))
   tl=(tl+(BK-1))//BK
   aq=tl
   for k in cutlass.range_constexpr(5):
    up=_d8(aq,Int32(1<<k))
    aq=aq+_U(Int32(I>=(1<<k)),up,Int32(0))
   aC=_bZ(_aL(Int32(cb+aq<=g0)&Int32(Z+I<nb)))
   au=cb+_K(aq,cutlass.max(aC-1,Int32(0)))
   tb=_U(Int32(aC>0),au,tb)
   b=b+aC
   cb=cb+_K(aq,Int32(31))
  n=_aw(Y+Int64(b)*4)
  a8=scale_log2*_aB(mKs.iterator.toint())
  ax=mPT.shape[1]
  aM=mPT.iterator.toint()
  kc=mK.iterator.toint()
  vc=mV.iterator.toint()
  N=g1-g0
  bp=b
  Q=tb
  O=n
  for s in cutlass.range_constexpr(F-1):
   if s<N:
    if g0+s>=Q+(O+BK-1)//BK:
     Q=Q+(O+BK-1)//BK
     bp=bp+1
     O=_aw(Y+Int64(bp)*4)
    _es(az+s*(BK*4),aA+s*4,aM,ax,bp,(g0+s-Q)*BK,O,V)
  _bi()
  cute.arch.griddepcontrol_wait()
  _by(0)
  cute.arch.barrier()
  for s in cutlass.range_constexpr(F-1):
   if s<N:
    _rZ(aD+s*(2*_cz),az+s*(BK*4),_n(aA+s*4),kc,vc,V)
   pe=s+F-1
   if pe<N:
    if g0+pe>=Q+(O+BK-1)//BK:
     Q=Q+(O+BK-1)//BK
     bp=bp+1
     O=_aw(Y+Int64(bp)*4)
    _es(az+(pe%F)*(BK*4),aA+(pe%F)*4,aM,ax,bp,(g0+pe-Q)*BK,O,V)
   _bi()
  aI=h
  qa=cute.make_rmem_tensor((16,),Int32)
  _s1(qa,mQ,b,aI,g,t,HQ)
  o=cute.make_rmem_tensor((16,),Float32)
  ol=cute.make_rmem_tensor((1,),Float32)
  ah=cute.make_rmem_tensor((1,),Float32)
  for k in cutlass.range_constexpr(16):
   o[k]=Float32(0.0)
  ol[0]=Float32(0.0)
  ah[0]=Float32(_gS)
  tn=(n+BK-1)//BK
  xo=xs+h*(18*32*4)+I*4
  for it in cutlass.range(N,unroll=1):
   _by(F-2)
   cute.arch.barrier()
   ay=it+F-1
   if ay<N:
    _rZ(aD+(ay%F)*(2*_cz),az+(ay%F)*(BK*4),_n(aA+(ay%F)*4),kc,vc,V)
   pe=ay+F-1
   if pe<N:
    if g0+pe>=Q+(O+BK-1)//BK:
     Q=Q+(O+BK-1)//BK
     bp=bp+1
     O=_aw(Y+Int64(bp)*4)
    _es(az+(pe%F)*(BK*4),aA+(pe%F)*4,aM,ax,bp,(g0+pe-Q)*BK,O,V)
   _bi()
   ks=aD+(it%F)*(2*_cz)
   kt=(g0+it-tb)*BK
   if kt+am*32<n:
    _mA(ks,ks+_cz,am*32,kt+am*32,qa,o,ol,ah,a8,I,h,am,n-1,n,1,0)
   if g0+it+1==cutlass.min(g1,tb+tn):
    aV=c-tb//w
    if am==1:
     _rp(o,ah,ol,xo)
    cute.arch.barrier()
    if am==0:
     _rr(o,ah,ol,xo)
     _vA(mO,mM,mL,o,ah,ol,((b*2+aI)*SPLITS+aV)*_a,I,am,1)
    if tb+tn<=g1:
     aJ=(tb+tn-1)//w-tb//w
     ap=Float32(0.0)
     for e in cutlass.range((SPLITS-1-aJ)*2,unroll=1):
      aN=((b*2+(e&1))*SPLITS+aJ+1+(e>>1))*_a
      _bx(mO.iterator.toint()+Int64(aN)*(BK*4)+V*16,ap,ap,ap,ap)
      if V<_a:
       _f8(mM,mL,aN+V,Float32(_gS),ap)
    if g0+it+1<g1:
     tb=tb+tn
     b=b+1
     n=_aw(Y+Int64(b)*4)
     tn=(n+BK-1)//BK
     _s1(qa,mQ,b,aI,g,t,HQ)
     for k in cutlass.range_constexpr(16):
      o[k]=Float32(0.0)
     ol[0]=Float32(0.0)
     ah[0]=Float32(_gS)
  _by(0)
@cute.jit
def _zj(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,stream,HQ:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 _zi(mQ,mK,mV,mPT,mLen,mKs,mO,mM,mL,scale_log2,HQ,SPLITS,CHUNK).launch(grid=(_ad*_aq,1,1),block=(_c,1,1),smem=_mz(),stream=stream,use_pdl=True,min_blocks_per_mp=_aq,preferred_smem_carveout=100)
@cute.jit
def _CP(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,stream,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 _CO(mQ,mK,mV,mPT,mLen,mKs,mO,mM,mL,scale_log2,L,WINDOW,P,HQ,HKV,SPLITS,CHUNK).launch(grid=(SPLITS,mLen.shape[0],HKV//2),block=(_c,1,1),smem=_lc(L,WINDOW,CHUNK),stream=stream,use_pdl=True,min_blocks_per_mp=_g8[L],preferred_smem_carveout=100)
def _z(dtype,shape,stride):
 return cute.runtime.make_fake_tensor(dtype,shape,stride=stride,assumed_align=16)
def _D3(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK):
 F=(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK)
 fn=_mB.get(F)
 if fn is None:
  assert L in(1,8)and HQ==_a*HKV and HKV%2==0 and CHUNK%BK==0,F
  assert not _gT(L,WINDOW,SPLITS,CHUNK)or WINDOW+L-1-SPLITS*CHUNK<=BK,(F,"the last split's remainder overflows its rows")
  ah=_g8[L]
  assert _cR(L,WINDOW,P)or ah*(_lc(L,WINDOW,CHUNK)+_aY)<=(_hN),(F,"smem breaks the stated occupancy")
  M,D=L*_a,BK
  Z,Y,I,O=cute.sym_int(),cute.sym_int(),cute.sym_int(),cute.sym_int()
  N=(I,HKV,SPLITS,M,D)
  V=_cR(L,WINDOW,P)
  if V:
   assert HKV==2 and SPLITS>=2,F
   assert _aq*(_mz()+_aY)<=_hN,F
  fn=cute.compile(_zj if V else _CP,_z(Float16,(Z,HQ,D),(HQ*D,D,1)),_z(Uint8,(Y,HKV*D),(HKV*D,1)),_z(Uint8,(Y,HKV*D),(HKV*D,1)),_z(Int32,(I,O),(O,1)),_z(Int32,(I,),(1,)),_z(Float32,(),()),_z(Float32,N,(HKV*SPLITS*M*D,SPLITS*M*D,M*D,D,1)),_z(Float32,N[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_z(Float32,N[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),*((HQ,SPLITS,CHUNK)if V else(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK)),options="--enable-tvm-ffi")
  _mB[F]=fn
 return fn
import collections
from cutlass.cute.nvgpu import warpgroup
_a5=_a*_a
_I=72
_av_Cfg=collections.namedtuple("_av_Cfg","NS LA RB OCC PREG CREG LREG")
_hg=_av_Cfg(NS=4,LA=3,RB=8,OCC=2,PREG=32,CREG=104,LREG=80)
_kM=_av_Cfg(NS=8,LA=7,RB=16,OCC=1,PREG=40,CREG=232,LREG=168)
_u=cutlass.Float8E4M3FN
_e5=0x38383838
_n5=1.0/256
_fz=float("-inf")
_mC=1<<24
_lu=None
_b1=_hg.OCC
_jx=384*_b1
_vC,_vB,_Dz=32,104,80
_mD={}
assert BK in(64,128)
for _av_c in(_hg,_kM):
 assert _av_c.PREG*128+_av_c.CREG*256==_av_c.LREG*_a0,("setmaxnreg budget",_av_c)
 assert _av_c.LREG*_a0*_av_c.OCC<=65536,("registers break the occupancy",_av_c)
 assert _av_c.LA<_av_c.NS and _av_c.RB>=2*_av_c.LA,("producer ring distances",_av_c)
 assert _av_c.RB&(_av_c.RB-1)==0,_av_c
assert _b1==2,"_av_schedule computes two virtual CTAs"
assert _hg.RB>=_hg.LA+1+_hg.NS,"dynamic key ring distance"
def _dJ(window):
 return _kM if window else _hg
def _qi(C):
 return _b1*(2*C.NS*BK*_c+2*_b*_I*BK+2*_a5*BK+C.RB*BK*4+2*C.NS*8+_V*4+8*_e*4+C.RB*4)+1024
def _wt(cfg,page_table_width):
 I=cfg["window"]
 V,F=cfg["batch"],cfg["num_kv_heads"]//2
 Q=_ad*_dJ(I).OCC//F
 O=max(1,Q//V)
 if I or F>1:
  ae=I+_a-1 if I else page_table_width*cfg["page_size"]
  Y=-(-(-(-ae//O))//BK)*BK
  N=-(-ae//Y)
  return N,Y,(N,V,F)
 Z=min(Q,(11*O+9)//10+1)
 return Z,-(-(-(-_mC//Z))//BK)*BK,(Q,1,F)
def _AZ(window,splits,chunk):
 return window==0 and splits*chunk>=_mC
@dsl_user_op
def _iZ(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*4),[_i(addr,Int64)],"ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,l",side_effects=True)
 return _au(F,Int32,4)
@dsl_user_op
def _dv(addr:Int32,a:Int32,b:Int32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32),_i(a,Int32),_i(b,Int32)],"st.shared.v2.b32 [$0], {$1, $2};","r,r,r",side_effects=True)
@dsl_user_op
def _dN(dst:Int32,src:Int64,size:Int32,*,loc=None,ip=None):
 _r(None,[_i(dst,Int32),_i(src,Int64),_i(size,Int32)],"cp.async.ca.shared.global [$0], [$1], 4, $2;","r,l,r",side_effects=True)
def _a4():
 cute.arch.inline_ptx("cp.async.wait_all;")
def _j():
 cute.arch.inline_ptx("fence.proxy.async.shared::cta;")
def _bI():
 cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;")
@cute.jit
def _eK(addr:Int32):
 cute.arch.inline_ptx("cp.async.mbarrier.arrive.shared::cta.b64 [{$r0}];",read_only_args=[addr])
@dsl_user_op
def _dP(addr:Int32,v:Int32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32),_i(v,Int32)],"st.shared.v4.b32 [$0], {$1, $1, $1, $1};","r,r",side_effects=True)
@dsl_user_op
def _t2(addr:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*4),[_i(addr,Int32)],"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _au(F,Int32,4)
@dsl_user_op
def _vD(addr:Int32,a:Int32,b:Int32,c:Int32,d:Int32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32)]+[_i(v,Int32)for v in(a,b,c,d)],"stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};","r,r,r,r,r",side_effects=True)
@dsl_user_op
def _mE(s:Float32,c:Float32,bias:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(v,Float32)for v in(s,c,bias)],"{\n\t.reg .f32 a;\n\tfma.rn.f32 a, $1, $2, $3;\n\tex2.approx.ftz.f32 $0, a;\n\t}","=f,f,f,f"))
@dsl_user_op
def _a8(x:Int32,y:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(x,Int32),_i(y,Int32)],"{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f16x2 lo, $1;\n\t""cvt.rn.satfinite.e4m3x2.f16x2 hi, $2;\n\tmov.b32 $0, {lo, hi};\n\t}","=r,r,r"))
@dsl_user_op
def _hD(*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[],"mov.u32 $0, %tid.x;","=r",side_effects=True))
@cute.jit
def _iu(ring:Int32,pt_row:Int64,i:Int32,key0:Int32,n:Int32,tid:Int32,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 if tid<BK:
  F=key0+tid
  N=Int32(F<n)
  I=F
  if const_expr(P>1):
   I=F//P
  _dN(ring+((i&(_dJ(WINDOW).RB-1))*BK+tid)*4,pt_row+Int64(I*N)*4,N*4)
@cute.jit
def _t1(kbase:Int32,vbase:Int32,ring:Int32,kc:Int64,vc:Int64,i:Int32,key0:Int32,n:Int32,tid:Int32,pair:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 ch=tid&7
 F=tid>>3
 C=_dJ(WINDOW)
 O=(i%C.NS)*(BK*_c)+F*_c+((ch^(F&7))<<4)
 Z=ring+(i&(C.RB-1))*(BK*4)
 Y=[_n(Z+(F+16*u)*4)for u in range(BK//16)]
 for u in cutlass.range_constexpr(BK//16):
  kk=F+16*u
  N=key0+kk
  I=Y[u]
  if const_expr(P>1):
   I=I*P+N%P
  V=Int32(N<n)
  Q=Int64(I*V)*(HKV*BK)+pair*_c+ch*16
  _aZ(kbase+O+u*16*_c,kc+Q,V*16)
  _aZ(vbase+O+u*16*_c,vc+Q,V*16)
@cute.jit
def _de(n:Int32,d:Int32)->Int32:
 F=n
 if d>0:
  F=((n+BK-1)//BK-d)*BK
 return F
@cute.jit
def _f9(mLen:cute.Tensor,b:Int32,k:Int32,n:Int32,dpool:Int32,WINDOW:cutlass.Constexpr):
 k=k+BK
 if const_expr(WINDOW==0):
  if k>=n:
   b=b+1
   k=Int32(0)
   n=_de(_aw(mLen.iterator.toint()+Int64(cutlass.min(b,mLen.shape[0]-1))*4),dpool)
 return b,k,n
@cute.jit
def _zn(n:Int32)->Int32:
 F=n&7
 if const_expr(BK==64):
  F=(n>>1)&3
 return F
@cute.jit
def _ba(vst:Int32,vt:Int32,h:Int32,warp:Int32,lane:Int32):
 m=lane>>3
 n=16*warp+(lane&7)+8*(m&1)
 O=_zn(n)
 N=vst+lane*_c+(((h*4+warp)^(lane&7))<<4)
 r=[_t2(N+F*32*_c)for F in range(BK//32)]
 for F in cutlass.range_constexpr(BK//32):
  a=_a7(r[F][0],r[F][1],0x6420)
  b=_a7(r[F][0],r[F][1],0x7531)
  c=_a7(r[F][2],r[F][3],0x6420)
  d=_a7(r[F][2],r[F][3],0x7531)
  _vD(vt+n*BK+(((2*F+(m>>1))^O)<<4),a,b,c,d)
@cute.jit
def _q8(mClaim:cute.Tensor,dk:Int32,j:Int32,live:Int32,pend:Int32,dyn:Int32,key0:Int32,ncl:Int32,bl:Int32,tid:Int32,bar:Int32):
 I=dk+(j&(_hg.RB-1))*4
 if tid==0:
  N=Int32(-1)
  if live!=0:
   F=mClaim.iterator.toint()+Int64(bl)*4
   k=pend
   if k<0:
    k=_bF(F,Int32(1))
   pend=Int32(-1)
   if k<dyn:
    N=key0+k*BK
    pend=_bF(F,Int32(1))
   if k==dyn+ncl-1:
    _aU(F,Int32(0))
  _x(I,N)
 _M(bar,Int32(128))
 return _n(I),pend
@cute.jit
def _A1(mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mClaim:cute.Tensor,ring:Int32,kbase:Int32,vbase:Int32,full:Int32,empty:Int32,dk:Int32,tid:Int32,pair:Int32,b0:Int32,k0:Int32,n0:Int32,ntiles:Int32,dyn:Int32,key0d:Int32,ncl:Int32,bl:Int32,nl:Int32,dpool:Int32,bar:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 C=_dJ(WINDOW)
 pt=mPT.iterator.toint()
 V=Int64(mPT.shape[1])*4
 Y,Z,ne=b0,k0,n0
 for u in cutlass.range_constexpr(C.LA):
  if u<ntiles:
   _iu(ring,pt+Int64(Y)*V,Int32(u),Z,ne,tid,P,WINDOW)
   Y,Z,ne=_f9(mLen,Y,Z,ne,dpool,WINDOW)
 cute.arch.griddepcontrol_wait()
 ah=pt+Int64(bl)*V
 O=dyn
 Q=Int32(-1)
 for u in cutlass.range_constexpr(C.LA):
  if dyn!=0:
   if u>=ntiles:
    F,Q=_q8(mClaim,dk,Int32(u),O,Q,dyn,key0d,ncl,bl,tid,bar)
    O=Int32(F>=0)
    if F>=0:
     _iu(ring,ah,Int32(u),F,nl,tid,P,WINDOW)
 _a4()
 _M(Int32(1),Int32(128*_b1))
 kc=mK.iterator.toint()
 vc=mV.iterator.toint()
 bg,kg,ng=b0,k0,n0
 for i in cutlass.range(ntiles,unroll=1):
  if i+C.LA<ntiles:
   _iu(ring,pt+Int64(Y)*V,i+C.LA,Z,ne,tid,P,WINDOW)
   Y,Z,ne=_f9(mLen,Y,Z,ne,dpool,WINDOW)
  elif dyn!=0:
   F,Q=_q8(mClaim,dk,i+C.LA,O,Q,dyn,key0d,ncl,bl,tid,bar)
   O=Int32(F>=0)
   if F>=0:
    _iu(ring,ah,i+C.LA,F,nl,tid,P,WINDOW)
  if i>=C.LA:
   _h(full+((i-C.LA)%C.NS)*8,((i-C.LA)//C.NS)&1)
  if i>=C.NS:
   _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
  _t1(kbase,vbase,ring,kc,vc,i,kg,ng,tid,pair,HKV,P,WINDOW)
  _Y(full+(i%C.NS)*8)
  bg,kg,ng=_f9(mLen,bg,kg,ng,dpool,WINDOW)
 if dyn!=0:
  i=ntiles
  F=_n(dk+(i&(C.RB-1))*4)
  while F>=0:
   ag,Q=_q8(mClaim,dk,i+C.LA,O,Q,dyn,key0d,ncl,bl,tid,bar)
   O=Int32(ag>=0)
   if ag>=0:
    _iu(ring,ah,i+C.LA,ag,nl,tid,P,WINDOW)
   if i>=C.LA:
    _h(full+((i-C.LA)%C.NS)*8,((i-C.LA)//C.NS)&1)
   if i>=C.NS:
    _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
   _t1(kbase,vbase,ring,kc,vc,i,F,nl,tid,pair,HKV,P,WINDOW)
   if tid==0:
    _eK(full+(i%C.NS)*8)
    _J(full+(i%C.NS)*8)
   else:
    _Y(full+(i%C.NS)*8)
   i=i+1
   F=_n(dk+(i&(C.RB-1))*4)
  if i>=C.NS:
   _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
  _J(full+(i%C.NS)*8)
@cute.jit
def _r1(acc:cute.Tensor,kt:Int32,t:Int32,w:Int32,seq:Int32,c1:Int32,WINDOW:cutlass.Constexpr):
 for Q in cutlass.range_constexpr(2):
  j=2*w+Q
  I=seq+j
  N=Int32(0)
  if const_expr(WINDOW>0):
   I=cutlass.min(c1-1,I)
   N=seq+j-(WINDOW-1)
  for c in cutlass.range_constexpr(BK//8):
   for O in cutlass.range_constexpr(2):
    F=kt+2*t+O+8*c
    i=O+2*Q+4*c
    acc[i]=_bj(Int32(F<=I)&Int32(F>=N),acc[i])
@cute.jit
def _bt(acc:cute.Tensor,mrun:cute.Tensor,alpha:cute.Tensor,c:Float32):
 for Y in cutlass.range_constexpr(2):
  F=[acc[2*Y+V+4*k]for V in range(2)for k in range(2)]
  for Z in cutlass.range_constexpr(2,BK//8):
   for V in cutlass.range_constexpr(2):
    q=V*2+(Z&1)
    F[q]=_N(F[q],acc[2*Y+V+4*Z])
  I=_N(_N(F[0],F[1]),_N(F[2],F[3]))
  I=_N(I,_f(I,Int32(1)))
  I=_N(I,_f(I,Int32(2)))
  O=mrun[Y]
  N=_N(O,I*c)
  Q=_W(N)
  alpha[Y]=_ay(O-Q)
  mrun[Y]=N
  ae=Float32(8.0)-Q
  for Z in cutlass.range_constexpr(BK//8):
   for V in cutlass.range_constexpr(2):
    i=2*Y+V+4*Z
    acc[i]=_mE(acc[i],c,ae)
@cute.jit
def _bn(acc:cute.Tensor,tOrP:cute.Tensor):
 N=cute.recast_tensor(tOrP,Int32)
 for I in cutlass.range_constexpr(BK//32):
  for O in cutlass.range_constexpr(2):
   for F in cutlass.range_constexpr(2):
    i=16*I+2*O+8*F
    N[4*I+O+2*F]=_O(acc[i],acc[i+1],acc[i+4],acc[i+5])
@cute.jit
def _cP(acc_O:cute.Tensor,alpha:cute.Tensor):
 for c in cutlass.range_constexpr(_I//8):
  for F in cutlass.range_constexpr(2):
   for I in cutlass.range_constexpr(2):
    i=I+2*F+4*c
    acc_O[i]=acc_O[i]*alpha[F]
@cute.jit
def _cF(tiled_mma_qk:cute.TiledMma,acc_S:cute.Tensor,tSrQ:cute.Tensor,tSrK:cute.Tensor,h:Int32,s:Int32):
 warpgroup.fence()
 F=cute.make_mma_atom(tiled_mma_qk.op)
 F.set(warpgroup.Field.ACCUMULATE,False)
 for I in cutlass.range_constexpr(2):
  cute.gemm(F,acc_S,tSrQ[None,None,I,h],tSrK[None,None,2*h+I,s],acc_S)
  F.set(warpgroup.Field.ACCUMULATE,True)
 warpgroup.commit_group()
@cute.jit
def _cS(tiled_mma_pv:cute.TiledMma,acc_O:cute.Tensor,tOrP:cute.Tensor,tOrVt:cute.Tensor,buf:Int32):
 warpgroup.fence()
 F=cute.make_mma_atom(tiled_mma_pv.op)
 F.set(warpgroup.Field.ACCUMULATE,True)
 for k in cutlass.range_constexpr(BK//32):
  cute.gemm(F,acc_O,tOrP[None,None,k],tOrVt[None,None,k,buf],acc_O)
 warpgroup.commit_group()
@cute.jit
def _lZ(kt:Int32,seq:Int32,c1:Int32,WINDOW:cutlass.Constexpr)->Int32:
 F=Int32(kt+BK>seq+1)
 if const_expr(WINDOW>0):
  F=Int32(kt+BK>cutlass.min(c1,seq+1))|Int32(kt<seq+(_a-1)-(WINDOW-1))
 return F
@cute.jit
def _DC(tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,acc_S:cute.Tensor,acc_O:cute.Tensor,tOrP:cute.Tensor,tSrQ:cute.Tensor,tSrK:cute.Tensor,tOrVt:cute.Tensor,mrun:cute.Tensor,alpha:cute.Tensor,c:Float32,vbase:Int32,vt_head:Int32,full:Int32,empty:Int32,bar:Int32,h:Int32,w:Int32,lane:Int32,t:Int32,gi0:Int32,ntiles:Int32,kt0:Int32,seq:Int32,kend:Int32,dyn:Int32,dk:Int32,WINDOW:cutlass.Constexpr):
 C=_dJ(WINDOW)
 O=gi0%C.NS
 _h(full+O*8,(gi0//C.NS)&1)
 _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,O)
 _ba(vbase+O*(BK*_c),vt_head+(gi0&1)*(_I*BK),h,w,lane)
 _j()
 warpgroup.wait_group(0)
 if lane==0:
  _J(empty+O*8)
 if _lZ(kt0,seq,kend,WINDOW)!=0:
  _r1(acc_S,kt0,t,w,seq,kend,WINDOW)
 _bt(acc_S,mrun,alpha,c)
 _M(bar,Int32(128))
 _bn(acc_S,tOrP)
 F=kt0
 for g in cutlass.range(gi0+1,gi0+ntiles,unroll=1):
  F=F+BK
  s=g%C.NS
  _h(full+s*8,(g//C.NS)&1)
  _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
  _ba(vbase+s*(BK*_c),vt_head+(g&1)*(_I*BK),h,w,lane)
  _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,_b*h+((g-1)&1))
  warpgroup.wait_group(1)
  if lane==0:
   _J(empty+s*8)
  if _lZ(F,seq,kend,WINDOW)!=0:
   _r1(acc_S,F,t,w,seq,kend,WINDOW)
  _bt(acc_S,mrun,alpha,c)
  warpgroup.wait_group(0)
  _j()
  _M(bar,Int32(128))
  if _aC(cutlass.min(alpha[0],alpha[1]))!=0:
   _cP(acc_O,alpha)
  _bn(acc_S,tOrP)
 V=gi0+ntiles-1
 if dyn!=0:
  g=gi0+ntiles
  _h(full+(g%C.NS)*8,(g//C.NS)&1)
  F=_n(dk+(g&(C.RB-1))*4)
  while F>=0:
   s=g%C.NS
   _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
   _ba(vbase+s*(BK*_c),vt_head+(g&1)*(_I*BK),h,w,lane)
   _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,_b*h+((g-1)&1))
   warpgroup.wait_group(1)
   if lane==0:
    _J(empty+s*8)
   if _lZ(F,seq,kend,WINDOW)!=0:
    _r1(acc_S,F,t,w,seq,kend,WINDOW)
   _bt(acc_S,mrun,alpha,c)
   warpgroup.wait_group(0)
   _j()
   _M(bar,Int32(128))
   if _aC(cutlass.min(alpha[0],alpha[1]))!=0:
    _cP(acc_O,alpha)
   _bn(acc_S,tOrP)
   g=g+1
   _h(full+(g%C.NS)*8,(g//C.NS)&1)
   F=_n(dk+(g&(C.RB-1))*4)
  V=g-1
 _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,_b*h+(V&1))
 warpgroup.wait_group(0)
@cute.jit
def _DB(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,acc_O:cute.Tensor,mrun:cute.Tensor,b:Int32,kvh:Int32,slot:Int32,w:Int32,g:Int32,t:Int32,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 O=((b*HKV+kvh)*SPLITS+slot)*_a5+16*w+g
 I=Float32(_n5)
 for N in cutlass.range_constexpr(2):
  F=O+8*N
  V=mO.iterator.toint()+Int64(F)*(BK*4)+t*16
  for Q in cutlass.range_constexpr(4):
   e=2*N+8*Q
   _bx(V+Q*64,acc_O[e]*I,acc_O[e+4]*I,acc_O[e+1]*I,acc_O[e+5]*I)
  if t==0:
   _bw(mM.iterator.toint()+Int64(F)*4,mrun[N])
   _bw(mL.iterator.toint()+Int64(F)*4,acc_O[2*N+32]*I)
@cute.jit
def _zm(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,b:Int32,pair:Int32,slot:Int32,tid:Int32,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 F=Float32(0.0)
 I=((b*HKV+pair*2)*SPLITS+slot)*_a5
 for Q in cutlass.range_constexpr(2):
  O=mO.iterator.toint()+Int64(I+Q*SPLITS*_a5)*(BK*4)
  for k in cutlass.range_constexpr(-(-_a5*BK//4//_jx)):
   i=k*_jx+tid
   if i<_a5*BK//4:
    _bx(O+i*16,F,F,F,F)
 if tid<2*_a5:
  N=I+(tid>>6)*(SPLITS*_a5)+(tid&(_a5-1))
  _bw(mM.iterator.toint()+Int64(N)*4,Float32(_fz))
  _bw(mL.iterator.toint()+Int64(N)*4,F)
@cute.jit
def _A0(mQ:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK:cute.Tensor,sVt:cute.Tensor,sQ:cute.Tensor,vbase:Int32,vtbase:Int32,full:Int32,empty:Int32,rec:Int32,seg:Int32,dk:Int32,tid:Int32,h:Int32,v:Int32,pair:Int32,WINDOW:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 tw=tid-128*(h+1)
 an=pair*2+h
 I=tiled_mma_qk.get_slice(tw)
 F=tiled_mma_pv.get_slice(tw)
 au=I.make_fragment_B(I.partition_B(sK))
 aw=I.make_fragment_A(I.partition_A(sQ))
 al=F.make_fragment_B(F.partition_B(sVt))
 aq=F.make_fragment_A(F.partition_shape_A((_a5,BK)))
 ag=cute.make_rmem_tensor(I.partition_shape_C((_a5,BK)),Float32)
 N=cute.make_rmem_tensor(F.partition_shape_C((_a5,_I)),Float32)
 O=cute.make_rmem_tensor((2,),Float32)
 ah=cute.make_rmem_tensor((2,),Float32)
 c=scale_log2*_aB(mKs.iterator.toint())
 cute.arch.griddepcontrol_wait()
 am=Int32(2)+2*v+h
 ak=sQ.iterator.toint()+h*(_a5*BK)
 Q=vtbase+h*(_b*_I*BK)
 _x(seg,_n(rec))
 _x(seg+4,Int32(0))
 _x(seg+8,_n(rec+4))
 _x(seg+12,_n(rec+20))
 while _n(seg+4)<_n(rec+16):
  b=_n(seg)
  gi=_n(seg+4)
  kt=_n(seg+8)
  n=_n(rec+8)
  V=_n(rec+12)
  Y=_n(rec+16)
  if const_expr(WINDOW==0):
   n=_aw(mLen.iterator.toint()+Int64(b)*4)
   V=n
   sb=_de(n,_n(rec+44))
   Y=cutlass.min(Y-gi,(sb+BK-1)//BK-kt//BK)
  _x(seg+4,gi+Y)
  aC=_hD()&127
  for u in cutlass.range_constexpr(_a5*BK//8//128):
   i=u*128+aC
   r=i>>3
   cq=i&7
   aA=mQ.iterator.toint()+((Int64(b*_a+(r>>3))*HQ+an*_a+(r&7))*BK+8*cq)*2
   x0,x1,x2,x3=_iZ(aA)
   _dv(ak+r*BK+(((cq>>1)^((r>>1)&3))<<4)+(cq&1)*8,_a8(x0,x1),_a8(x2,x3))
  _j()
  _M(am,Int32(128))
  for i in cutlass.range_constexpr(cute.size(N)):
   N[i]=Float32(0.0)
  for v1 in cutlass.range_constexpr(2):
   O[v1]=Float32(_fz)
  ae=_hD()&127
  ay=_n(rec+24)*Int32(gi+Y>=_n(rec+16))
  _DC(tiled_mma_qk,tiled_mma_pv,ag,N,aq,aw,au,al,O,ah,c,vbase,Q,full,empty,am,h,ae>>5,ae&31,ae&3,gi,Y,kt,n-_a,V,ay,dk,WINDOW)
  b=_n(seg)
  Z=_hD()&127
  _DB(mO,mM,mL,N,O,b,an,_n(seg+12),Z>>5,(Z>>2)&7,Z&3,HKV,SPLITS)
  _x(seg,b+1)
  _x(seg+8,Int32(0))
  _x(seg+12,Int32(0))
@cute.jit
def _av_schedule(mLen:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,cta0:Int32,tid:Int32,pair:Int32,CTAS:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 B=mLen.shape[0]
 am=mLen.iterator.toint()
 Z=tid&31
 ak=(B+31)//32
 aQ=_aw(am+Int64(cutlass.min(Z,B-1))*4)
 O,ah,an=Int32(0),Int32(0),Int32(1<<30)
 for r in cutlass.range(ak,unroll=1):
  i=r*32+Z
  ln=aQ
  if r>0:
   ln=_aw(am+Int64(cutlass.min(i,B-1))*4)
  tl=(ln+BK-1)//BK*Int32(i<B)
  tm=tl
  tn=tl+Int32(1<<30)*Int32(i>=B)
  for d in cutlass.range_constexpr(5):
   tl=tl+_b8(tl,Int32(1<<d))
   tm=cutlass.max(tm,_b8(tm,Int32(1<<d)))
   tn=cutlass.min(tn,_b8(tn,Int32(1<<d)))
  O=O+tl
  ah=cutlass.max(ah,tm)
  an=cutlass.min(an,tn)
 ap=max(SPLITS-1,1)
 W0=cutlass.max((O+CTAS-1)//CTAS,(ah+ap-1)//ap)
 D=Int32(_aP*CTAS)//B
 D=D*Int32(B<=_a2)*Int32(an-D>=W0)
 W=cutlass.max((O-B*D+CTAS-1)//CTAS,(ah-D+ap-1)//ap)
 ag=O-B*D
 V=cta0*W
 Y=V+W
 ay=cutlass.max(cutlass.min(V+W,ag)-V,Int32(0))
 az=cutlass.max(cutlass.min(Y+W,ag)-Y,Int32(0))
 ea=V+ay-1
 eb=Y+az-1
 aG,aw,na,aH,ax,nb,aU=Int32(0),Int32(0),Int32(0),Int32(0),Int32(0),Int32(0),Int32(0)
 aI,aM,aO,aK,aS=Int32(0),Int32(0),Int32(0),Int32(0),Int32(0)
 aJ,aN,aP,aL,aT=Int32(0),Int32(0),Int32(0),Int32(0),Int32(0)
 for r in cutlass.range(ak,unroll=1):
  i=r*32+Z
  ln=aQ
  if r>0:
   ln=_aw(am+Int64(cutlass.min(i,B-1))*4)
  tl=(ln+BK-1)//BK*Int32(i<B)
  dl=D*Int32(i<B)
  st=tl-dl
  I=st
  for d in cutlass.range_constexpr(5):
   I=I+_d8(I,Int32(1<<d))*Int32(Z>=(1<<d))
  I=I+aU
  N=I-st
  if tid<32:
   aR=I//W-N//W+Int32(I==ag)*Int32(ag%W!=0)
   ha=_aL(Int32(i<B)&Int32(N<=V)&Int32(V<I))
   if ha!=0:
    F=_bZ((ha&(Int32(0)-ha))-1)
    aG=r*32+F
    aw=_K(N,F)
    na=_K(ln,F)
   hb=_aL(Int32(i<B)&Int32(N<=Y)&Int32(Y<I))
   if hb!=0:
    F=_bZ((hb&(Int32(0)-hb))-1)
    aH=r*32+F
    ax=_K(N,F)
    nb=_K(ln,F)
   la=_aL(Int32(i<B)&Int32(ay>0)&Int32(N<=ea)&Int32(ea<I))
   if la!=0:
    F=_bZ((la&(Int32(0)-la))-1)
    aI=r*32+F
    aM=_K(dl,F)
    aO=_K(st,F)*BK
    aK=_K(aR,F)
    aS=_K(ln,F)
   lb=_aL(Int32(i<B)&Int32(az>0)&Int32(N<=eb)&Int32(eb<I))
   if lb!=0:
    F=_bZ((lb&(Int32(0)-lb))-1)
    aJ=r*32+F
    aN=_K(dl,F)
    aP=_K(st,F)*BK
    aL=_K(aR,F)
    aT=_K(ln,F)
  aC=(I-1)//W-N//W
  for v in cutlass.range_constexpr(_b1):
   sl=(cta0+v-(i*SPLITS)%CTAS+CTAS)%CTAS
   Q=_aL(Int32(i<B)&Int32(sl<SPLITS)&Int32(sl>aC))
   while Q!=0:
    F=_bZ((Q&(Int32(0)-Q))-1)
    _zm(mO,mM,mL,r*32+F,pair,_K(sl,F),tid,HKV,SPLITS)
    Q=Q&(Q-1)
  aU=_K(I,Int32(31))
 return((aG,V-aw,ay,cta0-aw//W,na,aM,aO,aK,aI,aS,D),(aH,Y-ax,az,cta0+1-ax//W,nb,aN,aP,aL,aJ,aT,D))
@cute.jit
def _DA(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,head0:Int32,split:Int32,tid:Int32,SPLITS:cutlass.Constexpr):
 F=Float32(0.0)
 for O in cutlass.range_constexpr(2):
  I=((head0+O)*SPLITS+split)*_a5
  N=mO.iterator.toint()+Int64(I)*(BK*4)
  for k in cutlass.range_constexpr(-(-_a5*BK//4//_a0)):
   i=k*_a0+tid
   if i<_a5*BK//4:
    _bx(N+i*16,F,F,F,F)
  if tid<_a5:
   _bw(mM.iterator.toint()+Int64(I+tid)*4,Float32(_fz))
   _bw(mL.iterator.toint()+Int64(I+tid)*4,F)
@cute.kernel
def _CQ(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mClaim:cute.Tensor,scale_log2:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK_layout:cute.ComposedLayout,sVt_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 assert WINDOW==0,"the balanced family serves full layers"
 C=_dJ(WINDOW)
 KS=C.NS*BK*_c
 aq=2*_b*_I*BK
 QS=2*_a5*BK
 BS=2*C.NS*8
 I,_,_=cute.arch.thread_idx()
 aD,_,ag=cute.arch.block_idx()
 cute.arch.griddepcontrol_launch_dependents()
 F=cutlass.memory.SmemAllocator()
 aj=F.allocate_array(Uint8,num_elems=_b1*KS,byte_alignment=1024)
 am=F.allocate_array(Uint8,num_elems=_b1*KS,byte_alignment=1024)
 Z=F.allocate_array(Uint8,num_elems=_b1*aq,byte_alignment=1024)
 ax=F.allocate_array(Uint8,num_elems=_b1*QS,byte_alignment=1024)
 az=F.allocate_array(Int32,num_elems=_b1*C.RB*BK,byte_alignment=16).toint()
 N=F.allocate_array(cutlass.Int64,num_elems=_b1*2*C.NS,byte_alignment=8).toint()
 au=F.allocate_array(Int32,num_elems=_b1*_V,byte_alignment=16).toint()
 aA=F.allocate_array(Int32,num_elems=_b1*8*_e,byte_alignment=16).toint()
 ay=F.allocate_array(Int32,num_elems=_b1*C.RB,byte_alignment=16).toint()
 aw=_av_schedule(mLen,mO,mM,mL,aD*_b1,I,ag,_ad*C.OCC//(HKV//2),HKV,SPLITS)
 Q=Int32(0)
 for v in cutlass.range_constexpr(_b1):
  b,t0,nt,aB,n,dl,kl,cl,bl,nl,ah=aw[v]
  Q=Q+nt
  if I==0:
   r=au+v*(_V*4)
   _x(r,b)
   _x(r+4,t0*BK)
   _x(r+8,n)
   _x(r+12,_de(n,ah))
   _x(r+16,nt)
   _x(r+20,aB)
   _x(r+24,dl)
   _x(r+28,kl)
   _x(r+32,cl)
   _x(r+36,bl)
   _x(r+40,nl)
   _x(r+44,ah)
 if Q>0:
  if I==0:
   for s in cutlass.range_constexpr(_b1*C.NS):
    _L(N+(s//C.NS)*BS+(s%C.NS)*8,Int32(128))
    _L(N+(s//C.NS)*BS+(C.NS+s%C.NS)*8,Int32(8))
   _bI()
  ae=Z.toint()
  if I<128:
   ak=8*BK//16
   nb=2*_b*_b1
   for k in cutlass.range_constexpr(-(-nb*ak//128)):
    i=k*128+I
    if i<nb*ak:
     _dP(ae+(i//ak)*(_I*BK)+64*BK+(i%ak)*16,Int32(_e5))
   _j()
  cute.arch.sync_threads()
  O=cute.arch.make_warp_uniform(I//128)
  if O<_b1:
   cute.arch.setmaxregister_decrease(_vC)
   r=au+O*(_V*4)
   _A1(mK,mV,mPT,mLen,mClaim,az+O*(C.RB*BK*4),aj.toint()+O*KS,am.toint()+O*KS,N+O*BS,N+O*BS+C.NS*8,ay+O*(C.RB*4),I-128*O,ag,_n(r),_n(r+4),_n(r+12),_n(r+16),_n(r+24),_n(r+28),_n(r+32),_n(r+36),_n(r+40),_n(r+44),Int32(6)+O,HKV,P,WINDOW)
  else:
   cute.arch.setmaxregister_increase(_vB)
   v=(O-_b1)>>1
   sK=cute.make_tensor(cute.recast_ptr(aj+cute.assume(v*KS,divby=1024),sK_layout.inner,dtype=_u),sK_layout.outer)
   aG=cute.make_tensor(cute.recast_ptr(Z+cute.assume(v*aq,divby=1024),sVt_layout.inner,dtype=_u),sVt_layout.outer)
   sQ=cute.make_tensor(cute.recast_ptr(ax+cute.assume(v*QS,divby=1024),sQ_layout.inner,dtype=_u),sQ_layout.outer)
   aH=aA+(cute.arch.make_warp_uniform(I//32)-4*_b1)*(_e*4)
   _A0(mQ,mLen,mKs,mO,mM,mL,scale_log2,tiled_mma_qk,tiled_mma_pv,sK,aG,sQ,am.toint()+v*KS,ae+v*aq,N+v*BS,N+v*BS+C.NS*8,au+v*(_V*4),aH,ay+v*(C.RB*4),I-128*(_b1-1+2*v),(O-_b1)&1,v,ag,WINDOW,HQ,HKV,SPLITS)
@cute.jit
def _CR(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mClaim:cute.Tensor,scale_log2:Float32,stream,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 C=_dJ(WINDOW)
 K=cute.nvgpu.OperandMajorMode.K
 Z=warpgroup.OperandSource.RMEM
 N=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_a5,BK))
 I=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_a5,_I),a_source=Z)
 F=warpgroup.SmemLayoutAtomKind
 Q=cute.tile_to_shape(warpgroup.make_smem_layout_atom(F.K_SW128,_u),(BK,_c,C.NS),(0,1,2))
 Y=F.K_SW64 if const_expr(BK==64)else F.K_SW128
 O=cute.tile_to_shape(warpgroup.make_smem_layout_atom(Y,_u),(_I,BK,2*_b),(0,1,2))
 V=cute.tile_to_shape(warpgroup.make_smem_layout_atom(F.K_SW64,_u),(_a5,BK,2),(0,1,2))
 _CQ(mQ,mK,mV,mPT,mLen,mKs,mO,mM,mL,mClaim,scale_log2,N,I,Q,O,V,WINDOW,P,HQ,HKV,SPLITS,CHUNK).launch(grid=(_ad*C.OCC//(HKV//2)//_b1,1,HKV//2),block=(_jx,1,1),smem=_qi(C),stream=stream,use_pdl=True,min_blocks_per_mp=1,preferred_smem_carveout=100)
def _ov(C):
 return(2*C.NS*BK*_c+2*_b*_I*BK+2*_a5*BK+C.RB*BK*4+2*C.NS*8+1024)
@cute.jit
def _rs(ring:Int32,pt_row:Int64,tile:Int32,c0:Int32,c1:Int32,tid:Int32,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 if tid<BK:
  F=c0+tile*BK+tid
  N=Int32(F<c1)
  I=F
  if const_expr(P>1):
   I=F//P
  _dN(ring+((tile&(_dJ(WINDOW).RB-1))*BK+tid)*4,pt_row+Int64(I*N)*4,N*4)
@cute.jit
def _A2(kbase:Int32,vbase:Int32,ring:Int32,kc:Int64,vc:Int64,tile:Int32,c0:Int32,c1:Int32,tid:Int32,pair:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 ch=tid&7
 F=tid>>3
 C=_dJ(WINDOW)
 O=(tile%C.NS)*(BK*_c)+F*_c+((ch^(F&7))<<4)
 Z=ring+(tile&(C.RB-1))*(BK*4)
 Y=[_n(Z+(F+16*u)*4)for u in range(BK//16)]
 for u in cutlass.range_constexpr(BK//16):
  kk=F+16*u
  N=c0+tile*BK+kk
  I=Y[u]
  if const_expr(P>1):
   I=I*P+N%P
  V=Int32(N<c1)
  Q=Int64(I*V)*(HKV*BK)+pair*_c+ch*16
  _aZ(kbase+O+u*16*_c,kc+Q,V*16)
  _aZ(vbase+O+u*16*_c,vc+Q,V*16)
@cute.jit
def _zp(mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,ring:Int32,kbase:Int32,vbase:Int32,full:Int32,empty:Int32,tid:Int32,b:Int32,pair:Int32,c0:Int32,c1:Int32,ntiles:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 C=_dJ(WINDOW)
 F=mPT.iterator.toint()+Int64(b)*Int64(mPT.shape[1])*4
 for u in cutlass.range_constexpr(C.LA):
  if u<ntiles:
   _rs(ring,F,Int32(u),c0,c1,tid,P,WINDOW)
 cute.arch.griddepcontrol_wait()
 _a4()
 _M(Int32(1),Int32(128))
 O=mK.iterator.toint()
 Q=mV.iterator.toint()
 for i in cutlass.range(ntiles,unroll=1):
  if i+C.LA<ntiles:
   _rs(ring,F,i+C.LA,c0,c1,tid,P,WINDOW)
  if i>=C.LA:
   _h(full+((i-C.LA)%C.NS)*8,((i-C.LA)//C.NS)&1)
  if i>=C.NS:
   _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
  _A2(kbase,vbase,ring,O,Q,i,c0,c1,tid,pair,HKV,P,WINDOW)
  _Y(full+(i%C.NS)*8)
@cute.jit
def _e6(acc:cute.Tensor,kt:Int32,t:Int32,w:Int32,seq:Int32,c1:Int32,WINDOW:cutlass.Constexpr):
 for O in cutlass.range_constexpr(2):
  j=2*w+O
  Q=cutlass.min(c1-1,seq+j)
  I=Int32(0)
  if const_expr(WINDOW>0):
   I=seq+j-(WINDOW-1)
  for c in cutlass.range_constexpr(BK//8):
   for N in cutlass.range_constexpr(2):
    F=kt+2*t+N+8*c
    i=N+2*O+4*c
    acc[i]=_bj(Int32(F<=Q)&Int32(F>=I),acc[i])
@cute.jit
def _cn(kt:Int32,seq:Int32,c1:Int32,WINDOW:cutlass.Constexpr)->Int32:
 F=Int32(kt+BK>cutlass.min(c1,seq+1))
 if const_expr(WINDOW>0):
  F=F|Int32(kt<seq+(_a-1)-(WINDOW-1))
 return F
@cute.jit
def _zo(mQ:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK:cute.Tensor,sVt:cute.Tensor,sQ:cute.Tensor,vbase:Int32,vtbase:Int32,full:Int32,empty:Int32,tid:Int32,h:Int32,b:Int32,pair:Int32,split:Int32,seq:Int32,c0:Int32,c1:Int32,ntiles:Int32,WINDOW:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 tw=tid-128*(h+1)
 w=tw>>5
 V=tw&31
 g=V>>2
 t=V&3
 aw=pair*2+h
 O=tiled_mma_qk.get_slice(tw)
 N=tiled_mma_pv.get_slice(tw)
 an=O.make_fragment_B(O.partition_B(sK))
 ap=O.make_fragment_A(O.partition_A(sQ))
 ag=N.make_fragment_B(N.partition_B(sVt))
 ae=N.make_fragment_A(N.partition_shape_A((_a5,BK)))
 I=cute.make_rmem_tensor(O.partition_shape_C((_a5,BK)),Float32)
 F=cute.make_rmem_tensor(N.partition_shape_C((_a5,_I)),Float32)
 Z=cute.make_rmem_tensor((2,),Float32)
 Q=cute.make_rmem_tensor((2,),Float32)
 c=scale_log2*_aB(mKs.iterator.toint())
 cute.arch.griddepcontrol_wait()
 aj=Int32(2)+h
 au=sQ.iterator.toint()+h*(_a5*BK)
 for u in cutlass.range_constexpr(_a5*BK//8//128):
  i=u*128+tw
  r=i>>3
  cq=i&7
  aC=mQ.iterator.toint()+((Int64(b*_a+(r>>3))*HQ+aw*_a+(r&7))*BK+8*cq)*2
  x0,x1,x2,x3=_iZ(aC)
  _dv(au+r*BK+(((cq>>1)^((r>>1)&3))<<4)+(cq&1)*8,_a8(x0,x1),_a8(x2,x3))
 _j()
 _M(aj,Int32(128))
 for i in cutlass.range_constexpr(cute.size(F)):
  F[i]=Float32(0.0)
 for v1 in cutlass.range_constexpr(2):
  Z[v1]=Float32(_fz)
 Y=vtbase+h*(_b*_I*BK)
 _h(full,Int32(0))
 _cF(tiled_mma_qk,I,ap,an,h,Int32(0))
 _ba(vbase,Y,h,w,V)
 _j()
 warpgroup.wait_group(0)
 if V==0:
  _J(empty)
 if _cn(c0,seq,c1,WINDOW)!=0:
  _e6(I,c0,t,w,seq,c1,WINDOW)
 _bt(I,Z,Q,c)
 _M(aj,Int32(128))
 _bn(I,ae)
 for it in cutlass.range(1,ntiles,unroll=1):
  s=it%_dJ(WINDOW).NS
  _h(full+s*8,(it//_dJ(WINDOW).NS)&1)
  _cF(tiled_mma_qk,I,ap,an,h,s)
  _ba(vbase+s*(BK*_c),Y+(it&1)*(_I*BK),h,w,V)
  _cS(tiled_mma_pv,F,ae,ag,_b*h+((it-1)&1))
  warpgroup.wait_group(1)
  if V==0:
   _J(empty+s*8)
  kt=c0+it*BK
  if _cn(kt,seq,c1,WINDOW)!=0:
   _e6(I,kt,t,w,seq,c1,WINDOW)
  _bt(I,Z,Q,c)
  warpgroup.wait_group(0)
  _j()
  _M(aj,Int32(128))
  if _aC(cutlass.min(Q[0],Q[1]))!=0:
   _cP(F,Q)
  _bn(I,ae)
 _cS(tiled_mma_pv,F,ae,ag,_b*h+((ntiles-1)&1))
 warpgroup.wait_group(0)
 ay=((b*HKV+aw)*SPLITS+split)*_a5+16*w+g
 sc=Float32(_n5)
 for v1 in cutlass.range_constexpr(2):
  al=ay+8*v1
  aA=mO.iterator.toint()+Int64(al)*(BK*4)+t*16
  for cp in cutlass.range_constexpr(4):
   e=2*v1+8*cp
   _bx(aA+cp*64,F[e]*sc,F[e+4]*sc,F[e+1]*sc,F[e+5]*sc)
  if t==0:
   _bw(mM.iterator.toint()+Int64(al)*4,Z[v1])
   _bw(mL.iterator.toint()+Int64(al)*4,F[2*v1+32]*sc)
@cute.kernel
def _A3(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK_layout:cute.ComposedLayout,sVt_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 C=_dJ(WINDOW)
 I,_,_=cute.arch.thread_idx()
 O,b,ae=cute.arch.block_idx()
 cute.arch.griddepcontrol_launch_dependents()
 F=cutlass.memory.SmemAllocator()
 ag=F.allocate_array(Uint8,num_elems=C.NS*BK*_c,byte_alignment=1024)
 aj=F.allocate_array(Uint8,num_elems=C.NS*BK*_c,byte_alignment=1024)
 V=F.allocate_array(Uint8,num_elems=2*_b*_I*BK,byte_alignment=1024)
 am=F.allocate_array(Uint8,num_elems=2*_a5*BK,byte_alignment=1024)
 aw=F.allocate_array(Int32,num_elems=C.RB*BK,byte_alignment=16).toint()
 ak=F.allocate_array(cutlass.Int64,num_elems=2*C.NS,byte_alignment=8).toint()
 n=_aw(mLen.iterator.toint()+Int64(b)*4)
 aq=n-_a
 ap=Int32(0)
 if const_expr(WINDOW>0):
  ap=cutlass.max(aq-(WINDOW-1),Int32(0))
 c0=ap+O*CHUNK
 if c0<n:
  c1=cutlass.min(n,c0+CHUNK)
  Q=(c1-c0+BK-1)//BK
  Z=ak
  N=ak+C.NS*8
  Y=V.toint()
  if I==0:
   for s in cutlass.range_constexpr(C.NS):
    _L(Z+s*8,Int32(128))
    _L(N+s*8,Int32(8))
   _bI()
  if I<128:
   ah=8*BK//16
   for k in cutlass.range_constexpr(-(-2*_b*ah//128)):
    i=k*128+I
    if i<2*_b*ah:
     _dP(Y+(i//ah)*(_I*BK)+64*BK+(i%ah)*16,Int32(_e5))
   _j()
  cute.arch.sync_threads()
  sK=cute.make_tensor(cute.recast_ptr(ag,sK_layout.inner,dtype=_u),sK_layout.outer)
  ax=cute.make_tensor(cute.recast_ptr(V,sVt_layout.inner,dtype=_u),sVt_layout.outer)
  sQ=cute.make_tensor(cute.recast_ptr(am,sQ_layout.inner,dtype=_u),sQ_layout.outer)
  wg=cute.arch.make_warp_uniform(I//128)
  if wg==0:
   cute.arch.setmaxregister_decrease(C.PREG)
   _zp(mK,mV,mPT,aw,ag.toint(),aj.toint(),Z,N,I,b,ae,c0,c1,Q,HKV,P,WINDOW)
  else:
   cute.arch.setmaxregister_increase(C.CREG)
   _zo(mQ,mKs,mO,mM,mL,scale_log2,tiled_mma_qk,tiled_mma_pv,sK,ax,sQ,aj.toint(),Y,Z,N,I,wg-1,b,ae,O,aq,c0,c1,Q,WINDOW,HQ,HKV,SPLITS)
 else:
  _DA(mO,mM,mL,b*HKV+ae*2,O,I,SPLITS)
@cute.jit
def _A4(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,stream,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 C=_dJ(WINDOW)
 K=cute.nvgpu.OperandMajorMode.K
 Z=warpgroup.OperandSource.RMEM
 N=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_a5,BK))
 I=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_a5,_I),a_source=Z)
 F=warpgroup.SmemLayoutAtomKind
 Q=cute.tile_to_shape(warpgroup.make_smem_layout_atom(F.K_SW128,_u),(BK,_c,C.NS),(0,1,2))
 Y=F.K_SW64 if const_expr(BK==64)else F.K_SW128
 O=cute.tile_to_shape(warpgroup.make_smem_layout_atom(Y,_u),(_I,BK,2*_b),(0,1,2))
 V=cute.tile_to_shape(warpgroup.make_smem_layout_atom(F.K_SW64,_u),(_a5,BK,2),(0,1,2))
 _A3(mQ,mK,mV,mPT,mLen,mKs,mO,mM,mL,scale_log2,N,I,Q,O,V,WINDOW,P,HQ,HKV,SPLITS,CHUNK).launch(grid=(SPLITS,mLen.shape[0],HKV//2),block=(_a0,1,1),smem=_ov(C),stream=stream,use_pdl=True,min_blocks_per_mp=C.OCC,preferred_smem_carveout=100)
def _t0():
 global _lu
 if _lu is None:
  _lu=torch.zeros(_a2,dtype=torch.int32,device="cuda")
  torch.cuda.synchronize()
 return _lu
def _D4(WINDOW,P,HQ,HKV,SPLITS,CHUNK):
 I=(WINDOW,P,HQ,HKV,SPLITS,CHUNK)
 V=_mD.get(I)
 if V is None:
  assert HQ==_a*HKV and HKV%2==0 and CHUNK%BK==0,I
  C=_dJ(WINDOW)
  F=not _AZ(WINDOW,SPLITS,CHUNK)
  aj=(_ov if F else _qi)(C)
  assert(C.OCC if F else 1)*(aj+2048)<=228*1024,(I,"smem breaks the stated occupancy")
  assert F or _ad*C.OCC//(HKV//2)%_b1==0,(I,"virtual CTAs per pair")
  assert F or SPLITS<=_ad*C.OCC//(HKV//2),(I,"slots past the virtual CTAs stay unwritten")
  assert F or HKV==2,(I,"the balanced family's claim counters serve one kv-head pair")
  M,D=_a5,BK
  ag,ae,N,Q=cute.sym_int(),cute.sym_int(),cute.sym_int(),cute.sym_int()
  O=(N,HKV,SPLITS,M,D)
  Z=[_z(Float16,(ag,HQ,D),(HQ*D,D,1)),_z(Uint8,(ae,HKV*D),(HKV*D,1)),_z(Uint8,(ae,HKV*D),(HKV*D,1)),_z(Int32,(N,Q),(Q,1)),_z(Int32,(N,),(1,)),_z(Float32,(),()),_z(Float32,O,(HKV*SPLITS*M*D,SPLITS*M*D,M*D,D,1)),_z(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_z(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1))]
  if not F:
   Z.append(_z(Int32,(_a2,),(1,)))
  V=cute.compile(_A4 if F else _CR,*Z,Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),WINDOW,P,HQ,HKV,SPLITS,CHUNK,options="--enable-tvm-ffi --ptxas-options '-O1'")
  if not F:
   V=(lambda f:lambda*a:f(*a[:9],_t0(),a[9]))(V)
  _mD[I]=V
 return V
_s2=float("-inf")
@dsl_user_op
def _dm(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*4),[_i(addr,Int64)],"ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];","=f,=f,=f,=f,l",side_effects=True)
 return _au(F,Float32,4)
@dsl_user_op
def _bp(addr:Int64,take:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*4),[_i(addr,Int64),_i(take,Int32)],"{\n\t.reg .pred q;\n\tsetp.ne.b32 q, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t""mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t@q ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];\n\t}","=f,=f,=f,=f,l,r",side_effects=True)
 return _au(F,Float32,4)
@dsl_user_op
def _bX(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*2),[_i(addr,Int64)],"ld.global.L1::no_allocate.v2.b32 {$0, $1}, [$2];","=r,=r,l",side_effects=True)
 return _au(F,Int32,2)
@dsl_user_op
def _dK(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(x,Float32)],"rcp.approx.ftz.f32 $0, $1;","=f,f"))
@dsl_user_op
def _t(w:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*2),[_i(w,Int32)],"{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}","=f,=f,r")
 return _au(F,Float32,2)
@dsl_user_op
def _a9(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(x,Float32)],"{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}","=f,f"))
@dsl_user_op
def _bG(g:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(g,Float32)],"{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t""add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}","=f,f"))
def _f_(vals):
 while len(vals)>1:
  vals=[cute.arch.fmax(vals[i],vals[i+1])if i+1<len(vals)else vals[i]for i in range(0,len(vals),2)]
 return vals[0]
def _CU(SPLITS):
 F=4 if SPLITS<=16 else 9
 I=1
 while I<32 and I*F<SPLITS:
  I*=2
 K=(SPLITS+I-1)//I
 return I,1 if I<=4 else I//4,min(2,K)if SPLITS>=64 else K
@cute.kernel
def _CV(part_o:cute.Tensor,part_m:cute.Tensor,part_l:cute.Tensor,qkv:cute.Tensor,v_scale:cute.Tensor,out:cute.Tensor,SPLITS:cutlass.Constexpr,L:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SL:cutlass.Constexpr,NW:cutlass.Constexpr,E:cutlass.Constexpr):
 G=HQ//HKV
 M=L*G
 W=(2*HQ+2*HKV)*BK
 aS=4*NW//SL
 K=(SPLITS+SL-1)//SL
 ag,_,_=cute.arch.thread_idx()
 aN,_,_=cute.arch.block_idx()
 aL=ag>>3
 dg=ag&7
 al=aL%SL
 aD=aN*aS+aL//SL
 hq=aD%HQ
 t=aD//HQ
 b=t//L
 r=(t%L)*G+hq%G
 aU=hq//G
 aw=_g(qkv)+(Int64(t)*W+(HQ+2*HKV)*BK+hq*BK+4*dg)*2
 aJ=_bX(aw)
 aK=_bX(aw+64)
 vs=_d7(_g(v_scale))
 cute.arch.griddepcontrol_wait()
 aB=((b*HKV+aU)*SPLITS+al)*M+r
 aA=_g(part_m)+Int64(aB)*4
 ax=_g(part_l)+Int64(aB)*4
 Q=_g(part_o)+(Int64(aB)*BK+4*dg)*4
 I=Float32(_s2)
 ms,ls,os,aj=[],[],[],[]
 for k in cutlass.range_constexpr(K):
  au=const_expr((k+1)*SL<=SPLITS)
  Z=al+k*SL<SPLITS
  ae=Int32(k*SL*M)if au else Int32(cutlass.select_(Z,Int32(k*SL*M),Int32(0)))
  aj.append(ae)
  mk=_aB(aA+ae*4)
  ms.append(mk if au else Float32(cutlass.select_(Z,mk,I)))
  ls.append(_aB(ax+ae*4))
  if const_expr(k<E):
   os.append(list(_dm(Q+ae*(BK*4)))+list(_dm(Q+ae*(BK*4)+128)))
 for k in cutlass.range_constexpr(E,K):
  aG=Int32(cutlass.select_(ms[k]>I,Int32(1),Int32(0)))
  os.append(list(_bp(Q+aj[k]*(BK*4),aG))+list(_bp(Q+aj[k]*(BK*4)+128,aG)))
 mx=_f_(ms)
 for V in(8,16):
  if const_expr(V<8*SL):
   mx=cute.arch.fmax(mx,_f(mx,Int32(V)))
 am=ag>>5
 ay=ag&31
 if const_expr(SL>4):
  aE=cutlass.memory.SmemAllocator()
  ap=aE.allocate_array(Float32,num_elems=NW,byte_alignment=16).toint()
  N=aE.allocate_array(Float32,num_elems=NW*72,byte_alignment=16).toint()
  if ay==0:
   _ax(ap+am*4,mx)
  cute.arch.barrier()
  for w in cutlass.range_constexpr(NW):
   mx=cute.arch.fmax(mx,_aa(ap+w*4))
 O=[Float32(0.0)]*8
 F=Float32(0.0)
 aH=Float32(0.0)
 for k in cutlass.range_constexpr(K):
  az=ms[k]>I
  w=_ay(cute.arch.fmax(ms[k]-mx,I))
  F=F+w*Float32(cutlass.select_(az,ls[k],aH))
  for i in cutlass.range_constexpr(8):
   O[i]=O[i]+w*Float32(cutlass.select_(az,os[k][i],aH))
 for V in(8,16):
  if const_expr(V<8*SL):
   F=F+_f(F,Int32(V))
   for i in cutlass.range_constexpr(8):
    O[i]=O[i]+_f(O[i],Int32(V))
 if const_expr(SL>4):
  if ay<8:
   for i in cutlass.range_constexpr(8):
    _ax(N+(am*72+dg*9+i)*4,O[i])
   _ax(N+(am*72+dg*9+8)*4,F)
  cute.arch.barrier()
  for i in cutlass.range_constexpr(8):
   O[i]=_aa(N+(dg*9+i)*4)
  F=_aa(N+(dg*9+8)*4)
  for w in cutlass.range_constexpr(1,NW):
   for i in cutlass.range_constexpr(8):
    O[i]=O[i]+_aa(N+(w*72+dg*9+i)*4)
   F=F+_aa(N+(w*72+dg*9+8)*4)
 aT=vs*_dK(F)
 o=[_a9(O[i]*aT)for i in range(8)]
 ss=o[0]*o[0]
 for i in cutlass.range_constexpr(1,8):
  ss=cute.math.fma(o[i],o[i],ss)
 for V in(4,2,1):
  ss=ss+_f(ss,Int32(V))
 aQ=_bf(cute.math.fma(ss,1.0/BK,_at))
 g=list(_t(aJ[0]))+list(_t(aJ[1]))+list(_t(aK[0]))+list(_t(aK[1]))
 y=[(o[i]*aQ)*_bG(g[i])for i in range(8)]
 aF=al==0 if const_expr(SL<=4)else ag<8
 if aF:
  aI=_g(out)+(Int64(aD)*BK+4*dg)*2
  _al(aI,_v(y[0],y[1]),_v(y[2],y[3]))
  _al(aI+64,_v(y[4],y[5]),_v(y[6],y[7]))
@cute.jit
def _CW(part_o:cute.Tensor,part_m:cute.Tensor,part_l:cute.Tensor,qkv:cute.Tensor,v_scale:cute.Tensor,out:cute.Tensor,stream,SPLITS:cutlass.Constexpr,L:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SL:cutlass.Constexpr,NW:cutlass.Constexpr,E:cutlass.Constexpr):
 N=4*NW//SL
 I=(NW+NW*72)*4+32 if const_expr(SL>4)else 0
 F=dict(min_blocks_per_mp=_k,preferred_smem_carveout=100)if const_expr(NW==1)else{}
 _CV(part_o,part_m,part_l,qkv,v_scale,out,SPLITS,L,HQ,HKV,SL,NW,E).launch(grid=(out.shape[0]*(L*HQ//N),1,1),block=(32*NW,1,1),smem=I,stream=stream,use_pdl=True,**F)
_jD={}
def _D5(SPLITS,L,HQ,HKV,cfg=None):
 F,N,E=cfg or _CU(SPLITS)
 assert F&(F-1)==0 and(F<=4 or F==4*N)and(4*N//F)<=HQ and HQ%(4*N//F)==0,(F,N,HQ)
 O=(SPLITS,L,HQ,HKV,F,N,E)
 if O not in _jD:
  G=HQ//HKV
  B=cute.sym_int()
  po=cute.runtime.make_fake_tensor(Float32,(B,HKV,SPLITS,L*G,BK),stride=(HKV*SPLITS*L*G*BK,SPLITS*L*G*BK,L*G*BK,BK,1),assumed_align=16)
  V=[cute.runtime.make_fake_tensor(Float32,(B,HKV,SPLITS,L*G),stride=(HKV*SPLITS*L*G,SPLITS*L*G,L*G,1),assumed_align=16)for _ in range(2)]
  I=(2*HQ+2*HKV)*BK
  Z=cute.runtime.make_fake_tensor(BFloat16,(cute.sym_int(),I),stride=(I,1),assumed_align=16)
  vs=cute.runtime.make_fake_tensor(Float32,(),stride=(),assumed_align=4)
  Y=cute.runtime.make_fake_tensor(BFloat16,(B,L,HQ*BK),stride=(L*HQ*BK,HQ*BK,1),assumed_align=16)
  _jD[O]=cute.compile(_CW,po,V[0],V[1],Z,vs,Y,cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),SPLITS,L,HQ,HKV,F,N,E,options="--enable-tvm-ffi")
 return _jD[O]
import sys
import cutlass.utils
from cutlass import BFloat16,Float32,Int32,Int64,Uint8,const_expr
from cutlass import Float32,Int32,Int64,Uint8,const_expr
_qW={1:_kM,2:_av_Cfg(NS=8,LA=7,RB=16,OCC=1,PREG=32,CREG=112,LREG=96)}
_jp=_qW[1]
_lO=_a*16
_sF={2:66,3:39,4:30,5:22,6:17,7:15,8:15}
_ns={}
def _dH(splits):
 return 2 if 2<=splits<=_aq else 1
def _g4(np_):
 return 128*(1+2*np_)
assert all((C.NS,C.LA,C.RB,C.OCC)==(_jp.NS,_jp.LA,_jp.RB,1)and C.PREG*128+C.CREG*256*np_==C.LREG*_g4(np_)for np_,C in _qW.items())
def _hK(splits):
 return-(-_lO//splits)
def _qY(splits):
 C=_jp
 F=_hK(splits)
 return(2*C.NS*BK*_c+2*_dH(splits)*_b*_I*BK+2*_a5*BK+C.RB*BK*4+2*C.NS*8+splits*F*(BK+2)*4+F*BK*2+4096)
def _wU(cfg):
 I=cfg["batch"]*(cfg["num_kv_heads"]//2)
 N=-(-(cfg["window"]+_a-1)//BK)
 F=1
 for s in range(2,min(_a,N)+1):
  if I<=_sF[s]:
   F=s
 return F,(F,cfg["batch"],cfg["num_kv_heads"]//2)
@cute.jit
def _iU(n:Int32,split:Int32,WINDOW:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 O=n-_a
 N=cutlass.max(O-(WINDOW-1),Int32(0))
 F=(n-N+BK-1)//BK
 q=F//SPLITS
 r=F-q*SPLITS
 Z=split*q+cutlass.min(split,r)
 I=q+Int32(split<r)
 Q=N+Z*BK
 V=cutlass.min(n,Q+I*BK)
 return O,N,Q,V,I,cutlass.min(F,Int32(SPLITS))
@dsl_user_op
def _cA(addr:Int32,rank:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(addr,Int32),_i(rank,Int32)],"mapa.shared::cluster.u32 $0, $1, $2;","=r,r,r"))
@dsl_user_op
def _jj(addr:Int32,a:Float32,b:Float32,c:Float32,d:Float32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32),_i(a,Float32),_i(b,Float32),_i(c,Float32),_i(d,Float32)],"st.shared::cluster.v4.f32 [$0], {$1, $2, $3, $4};","r,f,f,f,f",side_effects=True)
@dsl_user_op
def _ji(addr:Int32,a:Float32,b:Float32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32),_i(a,Float32),_i(b,Float32)],"st.shared::cluster.v2.f32 [$0], {$1, $2};","r,f,f",side_effects=True)
def _fy():
 cute.arch.inline_ptx("barrier.cluster.arrive.relaxed.aligned;")
def _dG():
 cute.arch.inline_ptx("barrier.cluster.arrive.release.aligned;")
def _ch():
 cute.arch.inline_ptx("barrier.cluster.wait.acquire.aligned;")
@dsl_user_op
def _ln(addr:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*2),[_i(addr,Int32)],"ld.shared.v2.f32 {$0, $1}, [$2];","=f,=f,r",side_effects=True)
 return _au(F,Float32,2)
@cute.jit
def _rR(w,sn:Float32,cs:Float32,c:Int32):
 x=[]
 for i in cutlass.range_constexpr(4):
  V,Q=_bc(w[i])
  x+=[V,Q]
 I=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  I=I+_f(I,Int32(4>>m))
 r=_bf(_nA(I*Float32(1.0/BK),Float32(_at)))
 n=[_d1(v,r)for v in x]
 y=[]
 for j in cutlass.range_constexpr(4):
  s=_Z(sn,c*4+j)
  N=_Z(cs,c*4+j)
  e,o=n[2*j],n[2*j+1]
  y+=[_tM(_d1(e,N),_d1(o,s)),_nA(_d1(e,s),_d1(o,N))]
 return x,y
@cute.jit
def _jh(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,tok:Int32,lane:Int32,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr):
 F=(2*HQ+2*HKV)*BK
 w=_dV(mQKV.iterator.toint()+(Int64(tok)*F+HQ*BK+lane*8)*2)
 N=_cr(mPos.iterator.toint()+Int64(tok)*8)
 I=_cr(mLoc.iterator.toint()+Int64(tok)*8)
 return w,N,I
@cute.jit
def _CB(w,pos:Int64,loc:Int64,mK:cute.Tensor,mV:cute.Tensor,ks:Float32,vs:Float32,inv_freq:Float32,lane:Int32,store:Int32,HKV:cutlass.Constexpr):
 sn,Y=_dq(_d1(_cQ(pos),inv_freq))
 x,y=_rR(w,sn,Y,lane&7)
 F=lane<16
 V=Float32(cutlass.select_(F,ks,vs))
 rs=_bm(V)
 q=[_b_(Float32(cutlass.select_(F,y[i],x[i])),V,rs)for i in range(8)]
 Q=_O(q[0],q[1],q[2],q[3])
 O=_O(q[4],q[5],q[6],q[7])
 Z=mK.iterator.toint()
 N=mV.iterator.toint()+Int64(Int32(F))*(Z-mV.iterator.toint())
 if store!=0:
  _al(N+loc*(HKV*BK)+Int64((lane&15)*8),Q,O)
 return Q,O
@cute.jit
def _y3(mQKV:cute.Tensor,mPos:cute.Tensor,b:Int32,kvh:Int32,tw:Int32,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,NP:cutlass.Constexpr):
 F=(2*HQ+2*HKV)*BK
 O,N=[],[]
 for u in cutlass.range_constexpr(_a5*BK//8//(128*NP)):
  i=u*(128*NP)+tw
  r=i>>3
  I=b*_a+(r>>3)
  O.append(_dV(mQKV.iterator.toint()+(Int64(I)*F+(kvh*_a+(r&7))*BK+8*(i&7))*2))
  N.append(_cr(mPos.iterator.toint()+Int64(I)*8))
 return O,N
@cute.jit
def _CC(ws,ps,qbase:Int32,inv_freq:Float32,tw:Int32,NP:cutlass.Constexpr):
 for u in cutlass.range_constexpr(_a5*BK//8//(128*NP)):
  i=u*(128*NP)+tw
  r=i>>3
  I=i&7
  O,N=_dq(_d1(_cQ(ps[u]),inv_freq))
  _,y=_rR(ws[u],O,N,I)
  _dv(qbase+r*BK+(((I>>1)^((r>>1)&3))<<4)+(I&1)*8,_a8(_aQ(y[0],y[1]),_aQ(y[2],y[3])),_a8(_aQ(y[4],y[5]),_aQ(y[6],y[7])))
@cute.jit
def _Ae(mQKV:cute.Tensor,gate:Int32,b:Int32,split:Int32,tw:Int32,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 I=_hK(SPLITS)
 N=(2*HQ+2*HKV)*BK
 O=256*_dH(SPLITS)
 for k in cutlass.range_constexpr(-(-I*8//O)):
  c=k*O+tw
  Q=c>>3
  F=split*I+Q
  if(Int32(Q<I)&Int32(F<_lO))!=0:
   V=(Int64(b*_a+F//HQ)*N+(HQ+2*HKV)*BK+(F%HQ)*BK+(c&7)*8)*2
   _aZ(gate+c*16,mQKV.iterator.toint()+V,Int32(16))
@cute.jit
def _sG(acc_O:cute.Tensor,mrun:cute.Tensor,scr:Int32,tw:Int32):
 for i in cutlass.range_constexpr(32):
  _ax(scr+(i*128+tw)*4,acc_O[i])
 for F in cutlass.range_constexpr(2):
  _ax(scr+((32+F)*128+tw)*4,acc_O[32+2*F])
  _ax(scr+((34+F)*128+tw)*4,mrun[F])
@cute.jit
def _qX(acc_O:cute.Tensor,mrun:cute.Tensor,scr:Int32,tw:Int32):
 for F in cutlass.range_constexpr(2):
  V=_aa(scr+((34+F)*128+tw)*4)
  Q=mrun[F]
  Y=_N(Q,V)
  Z=_W(Y)
  N=_ay(Q-Z)
  O=_ay(V-Z)
  mrun[F]=Y
  for cc in cutlass.range_constexpr(8):
   for v0 in cutlass.range_constexpr(2):
    e=v0+2*F+4*cc
    acc_O[e]=cute.math.fma(acc_O[e],N,_aa(scr+(e*128+tw)*4)*O)
  e=32+2*F
  acc_O[e]=cute.math.fma(acc_O[e],N,_aa(scr+((32+F)*128+tw)*4)*O)
@cute.jit
def _DY(acc_O:cute.Tensor,mrun:cute.Tensor,stage:Int32,mls:Int32,split:Int32,h:Int32,w:Int32,g:Int32,t:Int32,SPLITS:cutlass.Constexpr):
 F=_hK(SPLITS)
 for I in cutlass.range_constexpr(2):
  N=(2*w+I)*16+8*h+g
  o=N//F
  V=split*F+N-o*F
  Q=_cA(stage+V*(BK*4)+t*16,o)
  for O in cutlass.range_constexpr(4):
   e=2*I+8*O
   _jj(Q+O*64,acc_O[e],acc_O[e+4],acc_O[e+1],acc_O[e+5])
  if t==0:
   _ji(_cA(mls+V*8,o),mrun[I],acc_O[2*I+32])
def _rQ(tw:Int32,pss:int,SPLITS:int):
 return(tw>>5)*4+pss*32*_dH(SPLITS)<_hK(SPLITS)
@cute.jit
def _wT(sg:cute.Tensor,gate:Int32,tw:Int32,SPLITS:cutlass.Constexpr):
 Q=_hK(SPLITS)
 O=32*_dH(SPLITS)
 V=tw&7
 for F in cutlass.range_constexpr(-(-Q//O)):
  if _rQ(tw,F,SPLITS):
   Y=cutlass.min(F*O+(tw>>3),Q-1)
   I=_ey(gate+Y*(BK*2)+V*8)
   N=_ey(gate+Y*(BK*2)+64+V*8)
   Z=list(_t(I[0]))+list(_t(I[1]))+list(_t(N[0]))+list(_t(N[1]))
   for i in cutlass.range_constexpr(8):
    sg[F*8+i]=_bG(Z[i])
@cute.jit
def _DJ(stage:Int32,mls:Int32,sg:cute.Tensor,mOut:cute.Tensor,vs:Float32,b:Int32,split:Int32,ns:Int32,tw:Int32,SPLITS:cutlass.Constexpr):
 Q=_hK(SPLITS)
 ay=tw>>3
 dg=tw&7
 F=Float32(_fz)
 O=Float32(0.0)
 am=32*_dH(SPLITS)
 for ag in cutlass.range_constexpr(-(-Q//am)):
  if _rQ(tw,ag,SPLITS):
   rl=ag*am+ay
   an=split*Q+rl
   aq=Int32(rl<Q)&Int32(an<_lO)
   rl=cutlass.min(rl,Q-1)
   N,al=[],[]
   for I in cutlass.range_constexpr(SPLITS):
    rs=I*Q+rl
    N.append(list(_ln(mls+rs*8)))
    oa=stage+rs*(BK*4)+dg*16
    al.append(list(_bz(oa))+list(_bz(oa+128)))
   ms=[Float32(cutlass.select_(ns>I,N[I][0],F))for I in range(SPLITS)]
   mx=ms[0]
   for I in cutlass.range_constexpr(1,SPLITS):
    mx=cute.arch.fmax(mx,ms[I])
   Y=cute.make_rmem_tensor((8,),Float32)
   for i in cutlass.range_constexpr(8):
    Y[i]=O
   V=O
   for I in cutlass.range_constexpr(SPLITS):
    ok=ms[I]>F
    wk=_ay(cute.arch.fmax(ms[I]-mx,F))
    V=V+wk*Float32(cutlass.select_(ok,N[I][1],O))
    for i in cutlass.range_constexpr(8):
     Y[i]=Y[i]+wk*Float32(cutlass.select_(ok,al[I][i],O))
   az=vs*_dK(V)
   o=[_a9(Y[i]*az)for i in range(8)]
   ss=o[0]*o[0]
   for i in cutlass.range_constexpr(1,8):
    ss=cute.math.fma(o[i],o[i],ss)
   for aC in(4,2,1):
    ss=ss+_f(ss,Int32(aC))
   aw=_bf(cute.math.fma(ss,1.0/BK,_at))
   y=[(o[i]*aw)*sg[ag*8+i]for i in range(8)]
   if aq!=0:
    ak=mOut.iterator.toint()+((Int64(b)*_lO+an)*BK+4*dg)*2
    _al(ak,_v(y[0],y[1]),_v(y[2],y[3]))
    _al(ak+64,_v(y[4],y[5]),_v(y[6],y[7]))
@cute.jit
def _tp(ring:Int32,pt_row:Int64,tile:Int32,c0:Int32,c1:Int32,tid:Int32,P:cutlass.Constexpr):
 if tid<BK:
  F=c0+tile*BK+tid
  N=Int32(F<c1)
  I=F
  if const_expr(P>1):
   I=F//P
  _dN(ring+((tile&(_jp.RB-1))*BK+tid)*4,pt_row+Int64(I*N)*4,N*4)
@cute.jit
def _Dj(kbase:Int32,vbase:Int32,ring:Int32,kc:Int64,vc:Int64,tile:Int32,c0:Int32,cend:Int32,tid:Int32,pair:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr):
 ch=tid&7
 F=tid>>3
 C=_jp
 O=(tile%C.NS)*(BK*_c)+F*_c+((ch^(F&7))<<4)
 Z=ring+(tile&(C.RB-1))*(BK*4)
 Y=[_n(Z+(F+16*u)*4)for u in range(BK//16)]
 for u in cutlass.range_constexpr(BK//16):
  kk=F+16*u
  N=c0+tile*BK+kk
  I=Y[u]
  if const_expr(P>1):
   I=I*P+N%P
  V=Int32(N<cend)
  Q=Int64(I*V)*(HKV*BK)+pair*_c+ch*16
  _aZ(kbase+O+u*16*_c,kc+Q,V*16)
  _aZ(vbase+O+u*16*_c,vc+Q,V*16)
@cute.jit
def _BM(mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,ring:Int32,kbase:Int32,vbase:Int32,full:Int32,empty:Int32,tid:Int32,b:Int32,pair:Int32,split:Int32,n:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 C=_jp
 Z,_,Q,V,F,_=_iU(n,split,WINDOW,SPLITS)
 Y=cutlass.min(V,Z)
 I=mPT.iterator.toint()+Int64(b)*Int64(mPT.shape[1])*4
 for u in cutlass.range_constexpr(C.LA):
  if u<F:
   _tp(ring,I,Int32(u),Q,V,tid,P)
 _a4()
 _M(Int32(1),Int32(128))
 kc=mK.iterator.toint()
 vc=mV.iterator.toint()
 for i in cutlass.range(F,unroll=1):
  if i+C.LA<F:
   _tp(ring,I,i+C.LA,Q,V,tid,P)
  if i>=C.LA:
   _h(full+((i-C.LA)%C.NS)*8,((i-C.LA)//C.NS)&1)
  if i>=C.NS:
   _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
  _Dj(kbase,vbase,ring,kc,vc,i,Q,Y,tid,pair,HKV,P)
  _Y(full+(i%C.NS)*8)
 _ch()
 _dG()
@cute.jit
def _iT(kst:Int32,vst:Int32,kt:Int32,seq:Int32,c1:Int32,jj:Int32,lane:Int32,lo:Int32,hi:Int32,p:Int32):
 I=seq+jj
 F=I-kt
 if(Int32(F>=0)&Int32(F<BK)&Int32(I<c1))!=0:
  O=lane&15
  N=_U(Int32(lane<16),kst,vst)
  _dv(N+F*_c+(((O>>1)^(F&7))<<4)+(O&1)*8,lo,hi)
 _j()
 _M(Int32(_a)+p,Int32(256))
@cute.jit
def _DK(tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,acc_S:cute.Tensor,acc_O:cute.Tensor,mrun:cute.Tensor,alpha:cute.Tensor,tSrQ:cute.Tensor,tSrK:cute.Tensor,tOrP:cute.Tensor,tOrVt:cute.Tensor,kbase:Int32,vbase:Int32,vtbase:Int32,full:Int32,empty:Int32,h:Int32,p:Int32,w:Int32,lane:Int32,t:Int32,seq:Int32,c0:Int32,c1:Int32,own:Int32,c:Float32,jj:Int32,lo:Int32,hi:Int32,WINDOW:cutlass.Constexpr,NP:cutlass.Constexpr):
 Q=_jp.NS
 F=BK*_c
 Z=_b*(NP*h+p)
 N=vtbase+Z*(_I*BK)
 V=Int32(_e)+2*h+p
 s=p%Q
 I=c0+p*BK
 _h(full+s*8,(p//Q)&1)
 if I+BK>seq:
  _iT(kbase+s*F,vbase+s*F,I,seq,c1,jj,lane,lo,hi,p)
 _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
 _ba(vbase+s*F,N,h,w,lane)
 _j()
 warpgroup.wait_group(0)
 if lane==0:
  _J(empty+s*8)
 if _cn(I,seq,c1,WINDOW)!=0:
  _e6(acc_S,I,t,w,seq,c1,WINDOW)
 _bt(acc_S,mrun,alpha,c)
 _M(V,Int32(128))
 _bn(acc_S,tOrP)
 for k in cutlass.range(1,own,unroll=1):
  Y=p+NP*k
  s=Y%Q
  I=c0+Y*BK
  _h(full+s*8,(Y//Q)&1)
  if I+BK>seq:
   _iT(kbase+s*F,vbase+s*F,I,seq,c1,jj,lane,lo,hi,p)
  _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
  _ba(vbase+s*F,N+(k&1)*(_I*BK),h,w,lane)
  _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,Z+((k-1)&1))
  warpgroup.wait_group(1)
  if lane==0:
   _J(empty+s*8)
  if _cn(I,seq,c1,WINDOW)!=0:
   _e6(acc_S,I,t,w,seq,c1,WINDOW)
  _bt(acc_S,mrun,alpha,c)
  warpgroup.wait_group(0)
  _j()
  _M(V,Int32(128))
  if _aC(cutlass.min(alpha[0],alpha[1]))!=0:
   _cP(acc_O,alpha)
  _bn(acc_S,tOrP)
 _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,Z+((own-1)&1))
 warpgroup.wait_group(0)
@cute.jit
def _BK(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK:cute.Tensor,sVt:cute.Tensor,sQ:cute.Tensor,kbase:Int32,vbase:Int32,vtbase:Int32,full:Int32,empty:Int32,stage:Int32,mls:Int32,gate:Int32,tid:Int32,cw:Int32,b:Int32,pair:Int32,split:Int32,n:Int32,WINDOW:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 Z=_dH(SPLITS)
 h=cw&1
 p=cw>>1
 ct=tid-128
 tw=ct&127
 w=tw>>5
 O=tw&31
 t=O&3
 aG=pair*2+h
 jj=4*h+w
 tq=p*128+tw
 ws,ps=_y3(mQKV,mPos,b,aG,tq,HQ,HKV,Z)
 nw,ax,aw=_jh(mQKV,mPos,mLoc,b*_a+jj,O,HQ,HKV)
 _Ae(mQKV,gate,b,split,ct,HQ,HKV,SPLITS)
 ks=_aB(mKs.iterator.toint())
 vs=_aB(mVs.iterator.toint())
 c=scale_log2*ks
 Q=_bm(cute.math.pow(theta,Float32(2*O)*Float32(1.0/BK)))
 ah,_,c0,c1,Y,ns=_iU(n,split,WINDOW,SPLITS)
 ap=(Y-p+Z-1)//Z
 I=tiled_mma_qk.get_slice(tw)
 F=tiled_mma_pv.get_slice(tw)
 aA=I.make_fragment_B(I.partition_B(sK))
 aB=I.make_fragment_A(I.partition_A(sQ))
 an=F.make_fragment_B(F.partition_B(sVt))
 az=F.make_fragment_A(F.partition_shape_A((_a5,BK)))
 aj=cute.make_rmem_tensor(I.partition_shape_C((_a5,BK)),Float32)
 N=cute.make_rmem_tensor(F.partition_shape_C((_a5,_I)),Float32)
 V=cute.make_rmem_tensor((2,),Float32)
 ak=cute.make_rmem_tensor((2,),Float32)
 ae=Int32(_b)+h
 _CC(ws,ps,sQ.iterator.toint()+h*(_a5*BK),Q,tq,Z)
 _j()
 lo=Int32(0)
 hi=Int32(0)
 if(Int32(c0<=ah+jj)&Int32(ah+jj<c1))!=0:
  lo,hi=_CB(nw,ax,aw,mK,mV,ks,vs,Q,O,Int32(p==0),HKV)
 _M(ae,Int32(128*Z))
 for i in cutlass.range_constexpr(cute.size(N)):
  N[i]=Float32(0.0)
 for v1 in cutlass.range_constexpr(2):
  V[v1]=Float32(_fz)
 if ap>0:
  _DK(tiled_mma_qk,tiled_mma_pv,aj,N,V,ak,aB,aA,az,an,kbase,vbase,vtbase,full,empty,h,p,w,O,t,ah,c0,c1,ap,c,jj,lo,hi,WINDOW,Z)
 if const_expr(Z==2):
  if Y>0:
   aq=vtbase+h*(2*_b*_I*BK)
   _M(ae,Int32(256))
   if p==1:
    _sG(N,V,aq,tw)
   _M(ae,Int32(256))
   if p==0:
    _qX(N,V,aq,tw)
 _ch()
 if(Int32(Y>0)&Int32(p==0))!=0:
  _DY(N,V,stage,mls,split,h,w,O>>2,t,SPLITS)
 _a4()
 _dG()
 _M(Int32(_iG),Int32(256*Z))
 sg=cute.make_rmem_tensor((8*-(-_hK(SPLITS)//(32*Z)),),Float32)
 _wT(sg,gate,ct,SPLITS)
 _ch()
 _DJ(stage,mls,sg,mOut,vs,b,split,ns,ct,SPLITS)
@cute.kernel
def _Dk(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK_layout:cute.ComposedLayout,sVt_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 _H()
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 NP=_dH(SPLITS)
 C=_qW[NP]
 ak=_hK(SPLITS)
 I,_,_=cute.arch.thread_idx()
 ae,b,aj=cute.arch.block_idx()
 F=cutlass.memory.SmemAllocator()
 O=F.allocate_array(Uint8,num_elems=C.NS*BK*_c,byte_alignment=1024)
 ag=F.allocate_array(Uint8,num_elems=C.NS*BK*_c,byte_alignment=1024)
 Q=F.allocate_array(Uint8,num_elems=2*NP*_b*_I*BK,byte_alignment=1024)
 am=F.allocate_array(Uint8,num_elems=2*_a5*BK,byte_alignment=1024)
 au=F.allocate_array(Int32,num_elems=C.RB*BK,byte_alignment=16).toint()
 ah=F.allocate_array(cutlass.Int64,num_elems=2*C.NS,byte_alignment=8).toint()
 an=F.allocate_array(Float32,num_elems=SPLITS*ak*BK,byte_alignment=16).toint()
 aw=F.allocate_array(Float32,num_elems=SPLITS*ak*2,byte_alignment=16).toint()
 aq=F.allocate_array(Uint8,num_elems=ak*BK*2,byte_alignment=16).toint()
 n=_aw(mLen.iterator.toint()+Int64(b)*4)
 Y=ah
 N=ah+C.NS*8
 V=Q.toint()
 if I==0:
  for s in cutlass.range_constexpr(C.NS):
   _L(Y+s*8,Int32(128))
   _L(N+s*8,Int32(8))
  _bI()
 if I<128:
  Z=8*BK//16
  for k in cutlass.range_constexpr(-(-2*NP*_b*Z//128)):
   i=k*128+I
   if i<2*NP*_b*Z:
    _dP(V+(i//Z)*(_I*BK)+64*BK+(i%Z)*16,Int32(_e5))
  _j()
 cute.arch.sync_threads()
 _fy()
 sK=cute.make_tensor(cute.recast_ptr(O,sK_layout.inner,dtype=_u),sK_layout.outer)
 ax=cute.make_tensor(cute.recast_ptr(Q,sVt_layout.inner,dtype=_u),sVt_layout.outer)
 sQ=cute.make_tensor(cute.recast_ptr(am,sQ_layout.inner,dtype=_u),sQ_layout.outer)
 wg=cute.arch.make_warp_uniform(I//128)
 if wg==0:
  cute.arch.setmaxregister_decrease(C.PREG)
  _BM(mK,mV,mPT,au,O.toint(),ag.toint(),Y,N,I,b,aj,ae,n,HKV,P,WINDOW,SPLITS)
 else:
  cute.arch.setmaxregister_increase(C.CREG)
  _BK(mQKV,mPos,mLoc,mKs,mVs,mK,mV,mOut,scale_log2,theta,tiled_mma_qk,tiled_mma_pv,sK,ax,sQ,O.toint(),ag.toint(),V,Y,N,an,aw,aq,I,wg-1,b,aj,ae,n,WINDOW,HQ,HKV,SPLITS)
@cute.jit
def _Dl(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,stream,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 C=_jp
 K=cute.nvgpu.OperandMajorMode.K
 Z=warpgroup.OperandSource.RMEM
 N=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_a5,BK))
 I=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_a5,_I),a_source=Z)
 F=warpgroup.SmemLayoutAtomKind
 Q=cute.tile_to_shape(warpgroup.make_smem_layout_atom(F.K_SW128,_u),(BK,_c,C.NS),(0,1,2))
 Y=F.K_SW64 if const_expr(BK==64)else F.K_SW128
 O=cute.tile_to_shape(warpgroup.make_smem_layout_atom(Y,_u),(_I,BK,2*_dH(SPLITS)*_b),(0,1,2))
 V=cute.tile_to_shape(warpgroup.make_smem_layout_atom(F.K_SW64,_u),(_a5,BK,2),(0,1,2))
 _Dk(mQKV,mPos,mLoc,mLen,mPT,mKs,mVs,mK,mV,mOut,scale_log2,theta,N,I,Q,O,V,WINDOW,P,HQ,HKV,SPLITS).launch(use_pdl=True,grid=(SPLITS,mLen.shape[0],HKV//2),block=(_g4(_dH(SPLITS)),1,1),cluster=(SPLITS,1,1),smem=_qY(SPLITS),stream=stream,min_blocks_per_mp=C.OCC,preferred_smem_carveout=100)
def _Eg(WINDOW,P,HQ,HKV,SPLITS):
 N=(WINDOW,P,HQ,HKV,SPLITS)
 Y=_ns.get(N)
 if Y is None:
  assert WINDOW>0 and HQ==_a*HKV and HKV==2 and 1<=SPLITS<=_a,N
  assert _hK(SPLITS)<=4*32 and _qY(SPLITS)+1024<=228*1024,N
  D=BK
  F,V,I,O=cute.sym_int(),cute.sym_int(),cute.sym_int(),cute.sym_int()
  Q=(2*HQ+2*HKV)*D
  Y=cute.compile(_Dl,_z(cutlass.BFloat16,(F,Q),(Q,1)),_z(Int64,(F,),(1,)),_z(Int64,(F,),(1,)),_z(Int32,(I,),(1,)),_z(Int32,(I,O),(O,1)),_z(Float32,(1,),(1,)),_z(Float32,(1,),(1,)),_z(Uint8,(V,HKV*D),(HKV*D,1)),_z(Uint8,(V,HKV*D),(HKV*D,1)),_z(cutlass.BFloat16,(I,_a,HQ*D),(_a*HQ*D,HQ*D,1)),Float32(0.0),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),WINDOW,P,HQ,HKV,SPLITS,options="--enable-tvm-ffi")
  _ns[N]=Y
 return Y
_ab=(16,2,64)
_v9=math.log2(math.e)
def _pV(data,window):
 F=data["config"]
 return((F["num_q_heads"],F["num_kv_heads"],F["head_dim"])==_ab and F["page_size"]==1 and F["q_len"]==_a and F["window"]==window and bool(F["rope_theta"]))
def _tV(data):
 F,_,d=_ab
 return torch.empty((data["config"]["batch"],_a,F*d),dtype=torch.bfloat16,device=data["qkv"].device)
def _DZ(data,fn,out):
 F=data["config"]
 I,d=F["num_kv_heads"],F["head_dim"]
 fn(data["qkv"].contiguous().view(F["batch"]*_a,-1),data["positions"],data["cache_loc"],data["cache_seqlens"],data["page_table"],data["k_scale"].view(1),data["v_scale"].view(1),data["k_cache"].view(torch.uint8).view(-1,I*d),data["v_cache"].view(torch.uint8).view(-1,I*d),out,F["sm_scale"]*F["qk_scale_factor"]*_v9,float(F["rope_theta"]))
 return out
def _BL(window,cfg):
 I,F,_=_ab
 fns=[_Eg(window,1,I,F,_wU(dict(cfg,batch=b))[0])for b in range(1,cfg["batch"]+1)]
 def plan(data):
  if not _pV(data,window):
   return _bk(data)
  return _DZ(data,fns[min(data["config"]["batch"],len(fns))-1],_tV(data))
 return plan
from cutlass import BFloat16,Float32,Int32,Int64,const_expr,Uint8
_cq=_aE("mul")
_ix=_aE("add")
_ob=_aE("sub")
@dsl_user_op
def _rz(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(x,Float32)],"rsqrt.approx.ftz.f32 $0, $1;","=f,f"))
def _dh(vals):
 while len(vals)>1:
  vals=[cute.arch.fmax(vals[i],vals[i+1])for i in range(0,len(vals),2)]
 return vals[0]
_cU=BK*_c
_fX=float("-inf")
_dn=-2
_dx="last"
_bl="host"
_aV="cluster"
_kT=36*1024
_ml=228*1024
_fM=65536
_mT=4+4*72
_lg=(None,"wrap","early","nowait","relaxed","trace","tracenc")
_e7=("start","n","prep","tile0","tiles","stored","arrived","merged")
@dsl_user_op
def _b7(addr:Int64,ok:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*2),[_i(addr,Int64),_i(ok,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t""@p ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];\n\t}","=r,=r,l,r",side_effects=True)
 return _au(F,Int32,2)
@dsl_user_op
def _gD(addr:Int64,ok:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*4),[_i(addr,Int64),_i(ok,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t""mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t""@p ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];\n\t}","=r,=r,=r,=r,l,r",side_effects=True)
 return _au(F,Int32,4)
@dsl_user_op
def _cc(addr:Int64,ok:Int32,*,loc=None,ip=None)->Int64:
 return Int64(_r(T.i64(),[_i(addr,Int64),_i(ok,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b64 $0, 0;\n\t""@p ld.global.nc.s64 $0, [$1];\n\t}","=l,l,r",side_effects=True))
@dsl_user_op
def _ev(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(addr,Int64)],"ld.global.nc.b32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _cH(addr:Int64,ok:Int32,other:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(addr,Int64),_i(ok,Int32),_i(other,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t""@p ld.global.nc.b32 $0, [$1];\n\t}","=r,l,r,r",side_effects=True))
@dsl_user_op
def _bS(dst:Int32,src:Int64,size:Int32,ok:Int32,*,loc=None,ip=None):
 _r(None,[_i(dst,Int32),_i(src,Int64),_i(size,Int32),_i(ok,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p cp.async.cg.shared.global [$0], [$1], 16, $2;\n\t}","r,l,r,r",side_effects=True)
@cute.jit
def _bO(addr:Int32,a:Int32,b:Int32):
 cute.arch.inline_ptx("st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};",read_only_args=[addr,a,b])
@cute.jit
def _mm(addr:Int64,nbytes:Int32):
 cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};",read_only_args=[addr,nbytes])
@dsl_user_op
def _eO(addr:Int32,mbar:Int32,a:Float32,b:Float32,c:Float32,d:Float32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32),_i(mbar,Int32)]+[_i(v,Float32)for v in(a,b,c,d)],"st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$2, $3, $4, $5}, [$1];","r,r,f,f,f,f",side_effects=True)
@dsl_user_op
def _qs(addr:Int32,mbar:Int32,a:Float32,b:Float32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32),_i(mbar,Int32),_i(a,Float32),_i(b,Float32)],"st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [$0], {$2, $3}, [$1];","r,r,f,f",side_effects=True)
@dsl_user_op
def _do(addr:Int32,nbytes:Int32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32),_i(nbytes,Int32)],"mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;","r,r",side_effects=True)
def _di(sem):
 @dsl_user_op
 def f(addr:Int32,parity:Int32,*,loc=None,ip=None):
  _r(None,[_i(addr,Int32),_i(parity,Int32)],"{\n\t.reg .pred q;\nOL_CW:\n\t"f"mbarrier.try_wait.parity.{sem}.cluster.shared::cta.b64 q, [$0], $1;\n\t""@!q bra.uni OL_CW;\n\t}","r,r",side_effects=True)
 return f
_fZ=_di("acquire")
@dsl_user_op
def _cV(*,loc=None,ip=None):
 _r(None,[],"barrier.cluster.arrive.relaxed.aligned;","",side_effects=True)
@dsl_user_op
def _e8(*,loc=None,ip=None):
 _r(None,[],"barrier.cluster.wait.aligned;","",side_effects=True)
@dsl_user_op
def _aN(x:Int32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(x,Int32)],"mov.b32 $0, $1;","=f,r"))
def _yr(w,sn:Float32,cs:Float32,t:Int32,ROPE:cutlass.Constexpr):
 x=[]
 for i in range(8):
  lo,hi=_bc(w[i])
  x+=[lo,hi]
 N=[(x[4*m]*x[4*m]+x[4*m+1]*x[4*m+1])+(x[4*m+2]*x[4*m+2]+x[4*m+3]*x[4*m+3])for m in range(4)]
 I=[N[m]+_f(N[m],Int32(1))for m in range(4)]
 s2=(I[0]+I[2])+(I[1]+I[3])
 ss=s2+_f(s2,Int32(2))
 rr=_bf(_ix(ss*Float32(1.0/BK),Float32(_at)))
 n=[_cq(v,rr)for v in x]
 y=n
 if const_expr(ROPE):
  y=[]
  for m in range(4):
   for e in range(2):
    Q=8*m+2*t+e
    s=_Z(sn,Q)
    V=_Z(cs,Q)
    Y,Z=n[4*m+2*e],n[4*m+2*e+1]
    y+=[_ob(_cq(Y,V),_cq(Z,s)),_ix(_cq(Y,s),_cq(Z,V))]
 return y
@cute.jit
def _yq(w,sn:Float32,cs:Float32,ks:Float32,vs:Float32,krow:Int64,vrow:Int64,slot:Int32,kk:Int32,lane:Int32,ROPE:cutlass.Constexpr,VOFF:cutlass.Constexpr=_cU,hsel:Int32=Int32(-1)):
 c=lane&7
 x=[]
 for i in cutlass.range_constexpr(4):
  lo,hi=_bc(w[i])
  x+=[lo,hi]
 V=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  V=V+_f(V,Int32(4>>m))
 r=_bf(_ix(V*Float32(1.0/BK),Float32(_at)))
 n=[_cq(v,r)for v in x]
 y=n
 if const_expr(ROPE):
  y=[]
  for j in cutlass.range_constexpr(4):
   s=_Z(sn,c*4+j)
   Z=_Z(cs,c*4+j)
   e,o=n[2*j],n[2*j+1]
   y+=[_ob(_cq(e,Z),_cq(o,s)),_ix(_cq(e,s),_cq(o,Z))]
 Y=y
 if lane<16:
  rk=_bm(ks)
  q=[_b_(v,ks,rk)for v in Y]
  N,O=_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7])
  if Int32(hsel<0)|Int32((lane>>3)==hsel):
   _al(krow+Int64(lane*8),N,O)
   _bO(slot+((((lane>>1)^(kk&7))<<4)+(lane&1)*8),N,O)
 else:
  rv=_bm(vs)
  q=[_b_(v,vs,rv)for v in x]
  N,O=_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7])
  Q=lane-16
  if Int32(hsel<0)|Int32((Q>>3)==hsel):
   _al(vrow+Int64(Q*8),N,O)
   _bO(slot+VOFF+((((Q>>1)^(kk&7))<<4)+(Q&1)*8),N,O)
@cute.jit
def _tH(tile:Int32,ring:Int32,mbar:Int32,kc:Int64,vc:Int64,rows,t:Int32,SST:cutlass.Constexpr=2*_cU,VOFF:cutlass.Constexpr=_cU):
 st=ring+tile*SST
 V=t&7
 O=t>>3
 F=st+O*_c+((V^(O&7))<<4)
 for i in cutlass.range_constexpr(4):
  I=rows[i]
  N=_U(Int32(I>=0),Int32(16),Int32(0))
  Q=Int64(cutlass.max(I,Int32(0)))*_c+V*16
  Y=Int32(I!=_dn)
  _bS(F+16*i*_c,kc+Q,N,Y)
  _bS(F+16*i*_c+VOFF,vc+Q,N,Y)
 _Y(mbar+tile*8)
@cute.jit
def _sU(tile:Int32,ring:Int32,mbar:Int32,kc:Int64,vc:Int64,rows,t:Int32,hk:Int32,SST:cutlass.Constexpr,VOFF:cutlass.Constexpr):
 st=ring+tile*SST
 V=(t&3)+4*hk
 O=t>>2
 F=st+O*_c+((V^(O&7))<<4)
 for i in cutlass.range_constexpr(2):
  I=rows[i]
  N=_U(Int32(I>=0),Int32(16),Int32(0))
  Q=Int64(cutlass.max(I,Int32(0)))*_c+V*16
  Y=Int32(I!=_dn)
  _bS(F+32*i*_c,kc+Q,N,Y)
  _bS(F+32*i*_c+VOFF,vc+Q,N,Y)
 _Y(mbar+tile*8)
_aH=68
_qr=(BK+2)*4
@cute.jit
def _tI(xs:Int32,mOut:cute.Tensor,g01,g23,vs:Float32,b:Int32,row:Int32,rloc:Int32,ns:Int32,lane:Int32,L:cutlass.Constexpr,HQ:cutlass.Constexpr,SPLITS:cutlass.Constexpr,RPC:cutlass.Constexpr,PERM:cutlass.Constexpr=False):
 q=lane>>3
 dg=lane&7
 N=Float32(_fX)
 O=Float32(0.0)
 ms,ls,os=[],[],[]
 for k in cutlass.range_constexpr(SPLITS//4):
  s=q+4*k
  F=s<ns
  Y=xs+((s*RPC+rloc)*_aH)*4
  ms.append(cutlass.select_(F,_aa(Y+64*4),N))
  ls.append(cutlass.select_(F,_aa(Y+65*4),O))
  w=list(_c4(Y+16*dg))+list(_c4(Y+128+16*dg))
  os.append([cutlass.select_(F,_aN(x),O)for x in w])
 mx=_dh(ms)
 for V in(8,16):
  mx=cute.arch.fmax(mx,_f(mx,Int32(V)))
 Q=[O]*8
 I=O
 for k in cutlass.range_constexpr(SPLITS//4):
  F=ms[k]>N
  wk=_ay(cute.arch.fmax(ms[k]-mx,N))
  I=I+wk*Float32(cutlass.select_(F,ls[k],O))
  for i in cutlass.range_constexpr(8):
   Q[i]=Q[i]+wk*Float32(cutlass.select_(F,os[k][i],O))
 for V in(8,16):
  I=I+_f(I,Int32(V))
  for i in cutlass.range_constexpr(8):
   Q[i]=Q[i]+_f(Q[i],Int32(V))
 ap=vs*_dK(I)
 o=[_a9(Q[i]*ap)for i in range(8)]
 ss=o[0]*o[0]
 for i in cutlass.range_constexpr(1,8):
  ss=cute.math.fma(o[i],o[i],ss)
 for V in(4,2,1):
  ss=ss+_f(ss,Int32(V))
 am=_bf(cute.math.fma(ss,1.0/BK,_at))
 gv=list(_t(g01[0]))+list(_t(g01[1]))+list(_t(g23[0]))+list(_t(g23[1]))
 y=[(o[i]*am)*_bG(gv[i])for i in range(8)]
 if q==0:
  aj=_g(mOut)+((Int64(b)*(L*HQ)+row)*BK+(8 if const_expr(PERM)else 4)*dg)*2
  _al(aj,_v(y[0],y[1]),_v(y[2],y[3]))
  _al(aj+(8 if const_expr(PERM)else 64),_v(y[4],y[5]),_v(y[6],y[7]))
@cute.jit
def _wx(xs:Int32,mOut:cute.Tensor,gw:Int32,vs:Float32,b:Int32,row:Int32,rloc:Int32,lane:Int32,L:cutlass.Constexpr,HQ:cutlass.Constexpr,SPLITS:cutlass.Constexpr,RPC:cutlass.Constexpr):
 F=Float32(0.0)
 fo=((lane&2)<<4)+((lane>>2)<<2)+((lane&1)<<1)
 mv,lv,av,cv=[],[],[],[]
 for s in cutlass.range_constexpr(SPLITS):
  O=xs+((s*RPC+rloc)*_aH)*4
  ml=_ey(O+64*4)
  ov=_ey(O+4*fo)
  mv.append(_aN(ml[0]))
  lv.append(_aN(ml[1]))
  av.append(_aN(ov[0]))
  cv.append(_aN(ov[1]))
 mx=_dh(mv)
 I=[F,F]
 V=[F,F]
 Y=[F,F]
 for s in cutlass.range_constexpr(SPLITS):
  w=_ay(mv[s]-mx)
  I[s&1]=cute.math.fma(w,lv[s],I[s&1])
  V[s&1]=cute.math.fma(w,av[s],V[s&1])
  Y[s&1]=cute.math.fma(w,cv[s],Y[s&1])
 ae=vs*_dK(I[0]+I[1])
 o0=_a9((V[0]+V[1])*ae)
 o1=_a9((Y[0]+Y[1])*ae)
 Z=cute.math.fma(o1,o1,o0*o0)
 for ap in(16,8,4,2,1):
  Z=Z+_f(Z,Int32(ap))
 Q=_rz(cute.math.fma(Z,1.0/BK,_at))
 g0,g1=_t(gw)
 y0=(o0*Q)*_bG(g0)
 y1=(o1*Q)*_bG(g1)
 _aU(_g(mOut)+((Int64(b)*(L*HQ)+row)*BK+2*lane)*2,_v(y0,y1))
_eu=20*32*4
@dsl_user_op
def _bJ(x:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(x,Int32)],"movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;","=r,r"))
@dsl_user_op
def _bY(s0:Float32,s1:Float32,sl2:Float32,nm0:Float32,nm1:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(v,Float32)for v in(s0,s1,sl2,nm0,nm1)],"{\n\t.reg .f32 a, b;\n\tfma.rn.f32 a, $1, $3, $4;\n\tfma.rn.f32 b, $2, $3, $5;\n\t""ex2.approx.ftz.f32 a, a;\n\tex2.approx.ftz.f32 b, b;\n\tcvt.rn.f16x2.f32 $0, b, a;\n\t}","=r,f,f,f,f,f"))
def _em(tiled_mma,acc,tCrK,tCrQ,hh,s):
 F=cute.make_mma_atom(tiled_mma.op)
 F.set(warpgroup.Field.ACCUMULATE,False)
 for I in range(2):
  cute.gemm(F,acc,tCrK[None,None,2*hh+I,s],tCrQ[None,None,2*hh+I],acc)
  F.set(warpgroup.Field.ACCUMULATE,True)
def _cI(vst,hh,w4,lane):
 g=lane>>2
 t=lane&3
 V=4*hh+(g>>1)
 I=[]
 for Y in(0,1,8,9):
  N=16*w4+2*t+Y
  I.append(_ey(vst+N*_c+((V^(N&7))<<4)+8*(g&1)))
 a=[[None]*4 for _ in range(4)]
 for q in range(2):
  for F in range(2):
   Z,f1=_bE(_a7(I[2*q][F],I[2*q+1][F],0x5140))
   f2,f3=_bE(_a7(I[2*q][F],I[2*q+1][F],0x7362))
   a[0][2*q+F]=Z
   a[1][2*q+F]=f1
   a[2][2*q+F]=f2
   a[3][2*q+F]=f3
 return a
@cute.jit
def _kr(tiled_mma:cute.TiledMma,acc:cute.Tensor,tCrK:cute.Tensor,tCrQ:cute.Tensor,stg:Int32,hh:Int32,vst:Int32,kt:Int32,c1:Int32,o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,sl2:Float32,w4:Int32,lane:Int32):
 g=lane>>2
 warpgroup.fence()
 _em(tiled_mma,acc,tCrK,tCrQ,hh,stg)
 warpgroup.commit_group()
 a=_cI(vst,hh,w4,lane)
 warpgroup.wait_group(0)
 k0=kt+16*w4+g
 for v1 in cutlass.range_constexpr(2):
  ok=Int32(k0+8*v1<c1)
  for v0 in cutlass.range_constexpr(2):
   acc[2*v1+v0]=_bj(ok,acc[2*v1+v0])
 Q=[]
 F=[]
 for c in cutlass.range_constexpr(2):
  V=_N(acc[c],acc[2+c])
  for aj in(4,8,16):
   V=_N(V,_f(V,Int32(aj)))
  N=wm[c]
  I=_N(N,V*sl2)
  O=_W(I)
  F.append(_ay(N-O))
  wm[c]=I
  Q.append(Float32(0.0)-O)
 ak=_bY(acc[0],acc[1],sl2,Q[0],Q[1])
 al=_bY(acc[2],acc[3],sl2,Q[0],Q[1])
 if _aC(_ie(F[0],F[1]))!=0:
  for e in cutlass.range_constexpr(16):
   o[e]=o[e]*F[e&1]
  for c in cutlass.range_constexpr(2):
   wl[c]=wl[c]*F[c]
 b0=_bJ(ak)
 b1=_bJ(al)
 for i in cutlass.range_constexpr(4):
  d=_bh(a[i],b0,b1,[o[4*i+e]for e in range(4)])
  for e in cutlass.range_constexpr(4):
   o[4*i+e]=d[e]
 d=_bh([Int32(_eG)]*4,b0,b1,[wl[0],wl[1],wl[0],wl[1]])
 wl[0]=d[0]
 wl[1]=d[1]
@cute.jit
def _pm(tiled_mma:cute.TiledMma,acc0:cute.Tensor,acc1:cute.Tensor,tCrK:cute.Tensor,tCrQ:cute.Tensor,stg:Int32,hh:Int32,vst:Int32,kt:Int32,c1:Int32,o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,sl2:Float32,w4:Int32,lane:Int32,FIRST:cutlass.Constexpr):
 g=lane>>2
 warpgroup.fence()
 _em(tiled_mma,acc0,tCrK,tCrQ,hh,stg)
 _em(tiled_mma,acc1,tCrK,tCrQ,hh,stg+1)
 warpgroup.commit_group()
 a0=_cI(vst,hh,w4,lane)
 a1=_cI(vst+_cU,hh,w4,lane)
 warpgroup.wait_group(0)
 I=[acc0[e]for e in range(4)]+[acc1[e]for e in range(4)]
 k0=kt+16*w4+g
 for s in cutlass.range_constexpr(2):
  for v1 in cutlass.range_constexpr(2):
   ok=Int32(k0+64*s+8*v1<c1)
   for v0 in cutlass.range_constexpr(2):
    I[4*s+2*v1+v0]=_bj(ok,I[4*s+2*v1+v0])
 Y=[]
 F=[]
 for c in cutlass.range_constexpr(2):
  V=_N(_N(I[c],I[2+c]),_N(I[4+c],I[6+c]))
  for ap in(4,8,16):
   V=_N(V,_f(V,Int32(ap)))
  if const_expr(FIRST):
   wm[c]=V*sl2
   Y.append(Float32(0.0)-_W(V*sl2))
  else:
   O=wm[c]
   N=_N(O,V*sl2)
   Q=_W(N)
   F.append(_ay(O-Q))
   wm[c]=N
   Y.append(Float32(0.0)-Q)
 ah=Float32(0.0)
 d=[[ah]*4 for _ in range(4)]
 dl=[ah]*4
 if const_expr(not FIRST):
  if _aC(_ie(F[0],F[1]))!=0:
   for e in cutlass.range_constexpr(16):
    o[e]=o[e]*F[e&1]
   for c in cutlass.range_constexpr(2):
    wl[c]=wl[c]*F[c]
  d=[[o[4*i+e]for e in range(4)]for i in range(4)]
  dl=[wl[0],wl[1],wl[0],wl[1]]
 aa=[a0,a1]
 for s in cutlass.range_constexpr(2):
  b0=_bJ(_bY(I[4*s],I[4*s+1],sl2,Y[0],Y[1]))
  b1=_bJ(_bY(I[4*s+2],I[4*s+3],sl2,Y[0],Y[1]))
  a=aa[s]
  for i in cutlass.range_constexpr(4):
   d[i]=_bh(a[i],b0,b1,d[i])
  dl=_bh([Int32(_eG)]*4,b0,b1,dl)
 for i in cutlass.range_constexpr(4):
  for e in cutlass.range_constexpr(4):
   o[4*i+e]=d[i][e]
 wl[0]=dl[0]
 wl[1]=dl[1]
@cute.jit
def _hT(o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,xo:Int32):
 for j in cutlass.range_constexpr(4):
  _b3(xo+16*j,o[4*j],o[4*j+1],o[4*j+2],o[4*j+3])
 _b3(xo+64,wm[0],wm[1],wl[0],wl[1])
@cute.jit
def _t9(o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,xh:Int32):
 w=[[_aN(x)for j in range(5)for x in _c4(xh+s*_eu+16*j)]for s in range(3)]
 for c in cutlass.range_constexpr(2):
  V=[w[s][16+c]for s in range(3)]
  I=_N(_N(wm[c],V[0]),_N(V[1],V[2]))
  N=_W(I)
  Z=_ay(wm[c]-N)
  a=[_ay(V[s]-N)for s in range(3)]
  for i in cutlass.range_constexpr(8):
   e=2*i+c
   O=o[e]*Z
   for s in cutlass.range_constexpr(3):
    O=O+w[s][e]*a[s]
   o[e]=O
  F=wl[c]*Z
  for s in cutlass.range_constexpr(3):
   F=F+w[s][18+c]*a[s]
  wl[c]=F
  wm[c]=I
@cute.jit
def _kU(o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,xs:Int32,cmb:Int32,split:Int32,hh:Int32,lane:Int32,RPC:cutlass.Constexpr):
 g=lane>>2
 t=lane&3
 for c in cutlass.range_constexpr(2):
  V=hh*_a+2*t+c
  O=xs+((split*RPC+V%RPC)*_aH)*4
  F=V//RPC
  Q=_cA(O+16*g,F)
  N=_cA(cmb,F)
  _eO(Q,N,o[c],o[4+c],o[8+c],o[12+c])
  _eO(Q+128,N,o[2+c],o[6+c],o[10+c],o[14+c])
  if g==0:
   _qs(_cA(O+64*4,F),N,wm[c],wl[c])
def _g_(L,HQ,SPLITS):
 F=L*HQ
 I=1
 while I*2<=min(SPLITS,F)and F%(I*2)==0:
  I*=2
 N=F//I
 assert N<=16 and 16%N==0,(L,HQ,SPLITS)
 return I,16//N
def _vN(L,HQ,SPLITS):
 F=SPLITS*L*HQ*(BK*4+8)
 return _dx if F<=_kT and L*HQ==16 else _bl
@cute.kernel
def _zx(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mCtr:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,tiled_mma:cute.TiledMma,sK_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,MERGE:cutlass.Constexpr,PREFETCH:cutlass.Constexpr,PLANT:cutlass.Constexpr,NWG:cutlass.Constexpr,NS:cutlass.Constexpr,NRW:cutlass.Constexpr,WG1:cutlass.Constexpr,KVH:cutlass.Constexpr):
 _H()
 bu=NS>0
 NT=(CHUNK+BK-1)//BK
 O=NS if const_expr(bu)else NT
 bT=_c*NWG
 MT=1 if const_expr(L==1)else 2
 R=1 if const_expr(L==1)else 2
 M=L*_a
 W=(2*HQ+2*HKV)*BK
 ae=WINDOW>0
 dc=MERGE==_dx
 ax=MERGE==_aV
 ak=(L*HQ)//SPLITS
 NH,SL=_g_(L,HQ,SPLITS)
 au,_,_=cute.arch.thread_idx()
 Q,b,_=cute.arch.block_idx()
 aB,nb,_=cute.arch.grid_dim()
 hk=Int32(0)
 if const_expr(KVH):
  hk=b
  b=Int32(0)
 F=au>>5
 N=au&31
 g=N>>2
 t=N&3
 ah=au
 ap=Int32(0)
 if const_expr(NWG>1):
  ah=au&(_c-1)
  ap=F>>2
 h=F&1
 if const_expr(KVH):
  h=hk
 Y=ap
 if const_expr(KVH):
  Y=hk
 b5=(F>>1)&1
 aj=mPT.shape[1]
 a8=_g(mQKV)
 Z=cutlass.memory.SmemAllocator()
 aD=Z.allocate_array(Uint8,num_elems=O*2*_cU,byte_alignment=1024 if WG1 else 128)
 al=aD.toint()
 aM=_cU if const_expr(WG1)else 2*_cU
 an=O*_cU
 ag=Z.allocate_array(Int64,num_elems=O,byte_alignment=8).toint()
 c9=Z.allocate_array(Int32,num_elems=NT*BK,byte_alignment=16).toint()
 dz=Z.allocate_array(Float32,num_elems=_mU(MERGE,SL),byte_alignment=16).toint()
 aA=Z.allocate_array(Int32,num_elems=4,byte_alignment=16).toint()
 xo=al
 dx=2*NWG-1
 xo=Z.allocate_array(Float32,num_elems=2*3*_eu//4,byte_alignment=16).toint()
 bZ=aA
 bL=aD
 bL=Z.allocate_array(Uint8,num_elems=_a*_c,byte_alignment=1024)
 bZ=bL.toint()
 dm=aA
 xs=aA
 aG=aA
 if const_expr(ax):
  xs=Z.allocate_array(Float32,num_elems=SPLITS*ak*_aH,byte_alignment=16).toint()
  aG=Z.allocate_array(Int64,num_elems=1,byte_alignment=8).toint()
 cY=PLANT in("trace","tracenc")
 az=PLANT=="tracenc"
 ts=[]
 dA=aA
 n=_ev(_g(mLen)+Int64(b)*4)
 aC=Int32(1)
 bK=Int32(1)
 if const_expr(L==1):
  aC=Int32(F<2)
  if const_expr(KVH):
   aC=Int32(F==0)
  bK=aC|Int32(F==NRW)
 bM=[]
 for i in cutlass.range_constexpr(MT):
  for r in cutlass.range_constexpr(R):
   j=0 if const_expr(L==1)else 2*(2*b5+i)+r
   if const_expr(ae):
    bM.append(_cc(_g(mPos)+Int64(b*L+j)*8,bK))
 NR=1 if const_expr(L==1)else 2
 aT=Int32(1)
 if const_expr(L==1):
  aT=Int32(F==NRW)
 nw,bH=[],[]
 for u in cutlass.range_constexpr(NR):
  j=0 if const_expr(L==1)else 2*F+u
  bH.append(_cc(_g(mLoc)+Int64(b*L+j)*8,aT))
 ks=_bo(_g(mKs))
 vs=_bo(_g(mVs))
 aE=Int32(0)
 bd=Int32(1)
 aE=Q*ak
 V=Int32(1)
 if const_expr(KVH):
  aE=hk*_a+cutlass.min(Q,Int32(_a-1))
  V=Int32(Q<_a)
 aK=aE+cutlass.min(F,Int32(ak-1))
 aP=ax and WG1>0
 bB=a8+(Int64(b*L+aK//HQ)*W+(HQ+2*HKV)*BK+(aK%HQ)*BK+(8 if const_expr(aP)else 4)*(ah&7))*2
 aJ=bd&Int32(au<_c)
 if const_expr(ax):
  aJ=Int32(F<ak)&V
 bV=[Int32(0),Int32(0)]
 bW=[Int32(0),Int32(0)]
 gw=Int32(0)
 bh=_g(mPT)+Int64(b)*Int64(aj)*4
 kq=ah>>3
 dw=(NT*BK+bT-1)//bT
 aw=Int32(CHUNK)
 cT=[]
 if const_expr(ae and PREFETCH):
  if au==0:
   aU=aB
   bJ=Q
   if const_expr(KVH):
    aU=aB*HKV
    bJ=Q+aB*hk
   a9=((aj*4+aU-1)//aU+15)//16*16
   a7=cutlass.min(bJ*a9,aj*4)
   cn=cutlass.min(a7+a9,aj*4)
   a0=(Int64(b)*Int64(aj)*4+Int64(a7))//16*16
   a1=(Int64(b)*Int64(aj)*4+Int64(cn))//16*16
   if a1>a0:
    _mm(_g(mPT)+a0,Int32(a1-a0))
 if au==0:
  for i in cutlass.range_constexpr(O):
   _L(ag+i*8,Int32(_c))
  if const_expr(ax):
   _L(aG,Int32(1))
  cute.arch.mbarrier_init_fence()
 if const_expr(ax):
  _cV()
 if const_expr(ae):
  cute.arch.barrier()
 bN=n-L
 bG=Int32(0)
 if const_expr(ae):
  bG=cutlass.max(bN-(WINDOW-1),Int32(0))
 c0=bG+Q*aw
 c1=cutlass.min(n,c0+aw)
 ns=(n-bG+aw-1)//aw
 am=(cutlass.max(c1-c0,Int32(0))+BK-1)//BK
 if const_expr(ax and KVH):
  if V!=0:
   a5=_aH//4
   for r in cutlass.range_constexpr((SPLITS*a5+_c-1)//_c):
    i=ah+r*_c
    sd=i//a5
    cq=i-sd*a5
    if Int32(i<SPLITS*a5)&Int32(sd>=ns):
     _b3(xs+sd*(_aH*4)+cq*16,cutlass.select_(cq==16,Float32(_fX),Float32(0.0)),Float32(0.0),Float32(0.0),Float32(0.0))
 if const_expr(ax):
  if Int32(au==0)&V:
   _do(aG,ns*ak*_qr)
 aF=1 if const_expr(WG1 and bu)else NWG
 bS=(O+aF-1)//aF
 ig=cutlass.min(ap,Int32(aF-1))
 bC=Int32(ap<aF)
 bY=[]
 br=2 if const_expr(KVH)else 4
 bU=32 if const_expr(KVH)else 16
 bX=(ah>>2)if const_expr(KVH)else kq
 for k in cutlass.range_constexpr(bS):
  tt=ig+k*aF
  for i in cutlass.range_constexpr(br):
   aO=c0+(tt*BK+bU*i)+bX
   bY.append(_cH(bh+Int64(aO//P)*4,Int32(aO<c1),Int32(-1)))
 kc=_g(mK)
 vc=_g(mV)
 cP=cutlass.min(bN,c1)
 cz=cutlass.min(n,c1)
 for k in cutlass.range_constexpr(bS):
  tt=ig+k*aF
  if(tt<am)&(bC!=0):
   aV=[]
   for i in cutlass.range_constexpr(br):
    aO=c0+(tt*BK+bU*i)+bX
    v=bY[k*br+i]
    aV.append(_U(Int32(aO<cP),v,_U(Int32(aO<cz),Int32(_dn),Int32(-1))))
   if const_expr(KVH):
    _sU(tt,al,ag,kc,vc,aV,ah,hk,aM,an)
   else:
    _tH(tt,al,ag,kc,vc,aV,ah,aM,an)
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 qw=[]
 for i in cutlass.range_constexpr(MT):
  for r in cutlass.range_constexpr(R):
   j=0 if const_expr(L==1)else 2*(2*b5+i)+r
   cU=a8+((Int64(b*L+j)*W+(h*_a+g)*BK+4*t)*2)
   ba=[]
   for m in cutlass.range_constexpr(4):
    a,c=_b7(cU+32*m,aC)
    ba+=[a,c]
   qw.append(ba)
 for u in cutlass.range_constexpr(NR):
  j=0 if const_expr(L==1)else 2*F+u
  nw.append(_gD(a8+(Int64(b*L+j)*W+HQ*BK+N*8)*2,aT))
 if const_expr(KVH):
  gw=_cH(a8+(Int64(b*L+aK//HQ)*W+(HQ+2*HKV)*BK+(aK%HQ)*BK+2*N)*2,aJ,Int32(0))
 else:
  bV=_b7(bB,aJ)
  bW=_b7(bB+(8 if const_expr(aP)else 64),aJ)
 qa=cute.make_rmem_tensor((MT*16,),Int32)
 sn=[Float32(0.0)]*(MT*R)
 cs=[Float32(0.0)]*(MT*R)
 if const_expr(ae):
  aS=_bm(cute.math.pow(theta,Float32(2*N)*Float32(1.0/BK)))
 for i in cutlass.range_constexpr(MT):
  for r in cutlass.range_constexpr(R):
   if const_expr(ae):
    sn[i*R+r],cs[i*R+r]=_dq(_cq(_cQ(bM[i*R+r]),aS))
 if aC!=0:
  y=_yr(qw[0],sn[0],cs[0],t,ae)
  for m in cutlass.range_constexpr(4):
   _x(bZ+g*_c+(((4*h+m)^g)<<4)+4*t,_O(y[4*m],y[4*m+1],y[4*m+2],y[4*m+3]))
  _j()
 if const_expr(R==1):
  for m in cutlass.range_constexpr(4):
   qa[m*4+1]=Int32(0)
   qa[m*4+3]=Int32(0)
 for u in cutlass.range_constexpr(NR):
  j=0 if const_expr(L==1)else 2*F+u
  p=bN+j
  cG=Int32(F==NRW)&Int32(p>=c0)&Int32(p<c1)
  cF=sn[0]
  cf=cs[0]
  if cG!=0:
   kk=p-c0
   cD=al+(kk>>6)*aM+(kk&63)*_c
   b3=bH[u]*(HKV*BK)
   _yq(nw[u],cF,cf,ks,vs,_g(mK)+b3,_g(mV)+b3,cD,kk&7,N,ae,an,hk if const_expr(KVH)else Int32(-1))
   if const_expr(WG1):
    _j()
 bO=scale_log2*ks
 cute.arch.barrier()
 o=cute.make_rmem_tensor((MT*8*R*2,),Float32)
 ol=cute.make_rmem_tensor((MT*R,),Float32)
 cA=cute.make_rmem_tensor((MT*R,),Float32)
 for k in cutlass.range_constexpr(MT*8*R*2):
  o[k]=Float32(0.0)
 for k in cutlass.range_constexpr(MT*R):
  ol[k]=Float32(0.0)
  cA[k]=Float32(_fX)
 wo=cute.make_rmem_tensor((16,),Float32)
 wl=cute.make_rmem_tensor((2,),Float32)
 wm=cute.make_rmem_tensor((2,),Float32)
 w4=F&3
 for k in cutlass.range_constexpr(16):
  wo[k]=Float32(0.0)
 for c in cutlass.range_constexpr(2):
  wl[c]=Float32(0.0)
  wm[c]=Float32(_fX)
 sK=cute.make_tensor(cute.recast_ptr(aD,sK_layout.inner,dtype=_u),sK_layout.outer)
 sQ=cute.make_tensor(cute.recast_ptr(bL,sQ_layout.inner,dtype=_u),sQ_layout.outer)
 aH=tiled_mma.get_slice(ah)
 aW=aH.make_fragment_A(aH.partition_A(sK))
 aX=aH.make_fragment_B(aH.partition_B(sQ))
 bz=cute.make_rmem_tensor(aH.partition_shape_C((BK,_a)),Float32)
 I=Int32(0)
 aq=Int32(0)
 bD=Int32(0)
 if const_expr(WG1==2):
  bA=cute.make_rmem_tensor(aH.partition_shape_C((BK,_a)),Float32)
  bI=am>>1
  if bI>0:
   _h(ag,Int32(0))
   _h(ag+8,Int32(0))
   if const_expr(not az):
    _pm(tiled_mma,bz,bA,aW,aX,Int32(0),Y,al+an,c0,c1,wo,wl,wm,bO,w4,N,True)
   I=Int32(2%O)
   aq=Int32(2//O)
  for ip in cutlass.range(cutlass.max(bI-1,Int32(0)),unroll=1):
   it=2*ip+2
   _h(ag+I*8,aq)
   _h(ag+(I+1)*8,aq)
   if const_expr(not az):
    _pm(tiled_mma,bz,bA,aW,aX,I,Y,al+an+I*aM,c0+it*BK,c1,wo,wl,wm,bO,w4,N,False)
   I=I+2
   if I>=O:
    I=I-O
    aq=aq^1
  bD=2*bI
 for j in cutlass.range(am-bD,unroll=1):
  it=bD+j
  _h(ag+I*8,aq)
  if const_expr(not az):
   _kr(tiled_mma,bz,aW,aX,I,Y,al+an+I*aM,c0+it*BK,c1,wo,wl,wm,bO,w4,N)
  I=I+1
  if I>=O:
   I=I-O
   aq=aq^1
 dp=((b*HKV+h)*SPLITS+Q)*M
 xh=xo+ap*(3*_eu)+N*80
 if w4!=0:
  _hT(wo,wl,wm,xh+(w4-1)*_eu)
  cute.arch.barrier_arrive(barrier_id=2+ap,number_of_threads=_c)
 else:
  cute.arch.barrier(barrier_id=2+ap,number_of_threads=_c)
 _e8()
 if am>0:
  if w4==0:
   _t9(wo,wl,wm,xh)
   _kU(wo,wl,wm,xs,aG,Q,Int32(0)if const_expr(KVH)else ap,N,ak)
 dy=_g(mCtr)
 if Int32(F<ak)&V:
  if const_expr(PLANT!="nowait"):
   _fZ(aG,Int32(0))
 if Int32(F<ak)&V:
  if const_expr(KVH):
   _wx(xs,mOut,gw,vs,b,aE+F,F,N,L,HQ,SPLITS,ak)
  else:
   _tI(xs,mOut,bV,bW,vs,b,aE+F,F,ns,N,L,HQ,SPLITS,ak,aP)
  if const_expr(PLANT=="nowait"):
   _fZ(aG,Int32(0))
def _mU(MERGE,SL):
 return _mT
def _mV(L,CHUNK,NWG=1,MERGE=None,SPLITS=1,NS=0,WG1=0):
 I=(CHUNK+BK-1)//BK
 F=NS or I
 O=2*3*_eu+2*1024
 N=0
 return(F*2*_cU+F*8+I*BK*4+2*_c+_mU(MERGE,N)*4+16+(O)+16*len(_e7)+(L*16*_aH*4+8)+512+(1024))
@cute.jit
def _zy(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mCtr:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,stream,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,MERGE:cutlass.Constexpr,PREFETCH:cutlass.Constexpr,PLANT:cutlass.Constexpr,NWG:cutlass.Constexpr,NS:cutlass.Constexpr,NRW:cutlass.Constexpr,WG1:cutlass.Constexpr,KVH:cutlass.Constexpr):
 Q={"cluster":[SPLITS,1,1]}
 K=cute.nvgpu.OperandMajorMode.K
 N=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(BK,_a))
 O=warpgroup.SmemLayoutAtomKind
 F=cute.tile_to_shape(warpgroup.make_smem_layout_atom(O.K_SW128,_u),(BK,_c,NS or(CHUNK+BK-1)//BK),(0,1,2))
 I=cute.tile_to_shape(warpgroup.make_smem_layout_atom(O.K_SW128,_u),(_a,_c),(0,1))
 _zx(mQKV,mPos,mLoc,mLen,mPT,mKs,mVs,mK,mV,mO,mM,mL,mCtr,mOut,scale_log2,theta,N,F,I,L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,NWG,NS,NRW,WG1,KVH).launch(use_pdl=True,grid=(SPLITS,HKV if const_expr(KVH)else mLen.shape[0],1),block=(_c*NWG,1,1),smem=_mV(L,CHUNK,NWG,MERGE,SPLITS,NS,WG1),stream=stream,**Q,min_blocks_per_mp=_ae,preferred_smem_carveout=100)
_hm={}
_fp={}
_hl=None
def _oE():
 global _hl
 if _hl is None:
  _hl=torch.zeros(_o,dtype=torch.int32,device="cuda")
  torch.cuda.synchronize()
 return _hl
def _r9(key):
 if key not in _fp:
  _fp[key]=len(_fp)*BK
  assert _fp[key]+BK<=_o
 return _fp[key]
def _m(dtype,shape,stride,align=16):
 return cute.runtime.make_fake_tensor(dtype,shape,stride=stride,assumed_align=align)
def _Cd(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE=None,PREFETCH=1,PLANT=None,NWG=1,NS=0,NRW=0,WG1=0,KVH=0):
 MERGE=MERGE or _vN(L,HQ,SPLITS)
 F=(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,NWG,NS,NRW,WG1,KVH)
 if F not in _hm:
  assert L in(1,8)and HKV==2 and HQ==_a*HKV and WINDOW in(0,2048)and P>=1,F
  assert MERGE in(_dx,_bl,_aV)and PLANT in _lg and PREFETCH in(0,1),F
  assert 0<=NRW<4 and(L==1 or NRW==0),F
  assert WG1==0 or(L==1 and(NWG==2 or KVH)and MERGE in(_bl,_aV)),F
  assert not KVH or(L==1 and NWG==1 and WG1==2 and MERGE==_aV and SPLITS==16 and CHUNK==2*BK and NRW<4),F
  assert WG1 in(0,1,2)and(WG1!=2 or NS%2==0),F
  assert MERGE==_bl or L*HQ==16,"the last arriver and the cluster merge one 16-row pass"
  assert MERGE!=_aV or(L==1 and SPLITS in(4,8,16)),F
  assert NWG in(1,2,4)and(NWG==1 or L==1),F
  assert NS==0 or(WINDOW==0 and L==1 and NS%NWG==0 and 2*NWG<=NS<(CHUNK+63)//64),F
  Z=_mV(L,CHUNK,NWG,MERGE,SPLITS,NS,WG1)
  assert SPLITS<=_ad*_ae,(F,"the grid must fit in one wave")
  assert _ae*(Z+_aY)<=_ml,(F,Z)
  assert _ae*_c*NWG*128<=_fM
  M,D=L*_a,BK
  N,Y,I,Q,ag=(cute.sym_int()for _ in range(5))
  W=(2*HQ+2*HKV)*D
  O=(I,HKV,SPLITS,M,D)
  _hm[F]=cute.compile(_zy,_m(BFloat16,(N,W),(W,1)),_m(Int64,(N,),(1,)),_m(Int64,(N,),(1,)),_m(Int32,(I,),(1,)),_m(Int32,(I,Q),(Q,1)),_m(Float32,(1,),(1,)),_m(Float32,(1,),(1,)),_m(Uint8,(Y,HKV*D),(HKV*D,1)),_m(Uint8,(Y,HKV*D),(HKV*D,1)),_m(Float32,O,(HKV*SPLITS*M*D,SPLITS*M*D,M*D,D,1)),_m(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_m(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_m(Int32,(ag,),(1,),align=4),_m(BFloat16,(I,L,HQ*D),(L*HQ*D,HQ*D,1)),Float32(0.0),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,NWG,NS,NRW,WG1,KVH,options="--enable-tvm-ffi")
  _r9(F)
 return _hm[F],F
_rB=math.log2(math.e)
_rA={(1,2048):(16,128,_aV,1,0,dict(NRW=2,WG1=2,KVH=1)),}
def _Be(data,inst,part_o,part_m,part_l,out,ctr=None):
 V,Q=inst
 F=data["config"]
 Z,O,d=_ab
 N=F["batch"]*F["q_len"]
 if ctr is None:
  assert Q[9]not in("trace","tracenc"),"a trace launch writes stamps past its counters: pass its own ctr"
  I=_r9(Q)
  ctr=_oE()[I:I+BK]
 V(data["qkv"].contiguous().view(N,-1),data["positions"],data["cache_loc"],data["cache_seqlens"],data["page_table"],data["k_scale"].view(1),data["v_scale"].view(1),data["k_cache"].view(torch.uint8).view(-1,O*d),data["v_cache"].view(torch.uint8).view(-1,O*d),part_o,part_m,part_l,ctr,out,F["sm_scale"]*F["qk_scale_factor"]*_rB,float(F["rope_theta"]))
 return out
def _fY(data,splits):
 Y=data["config"]
 N,I=Y["batch"],Y["q_len"]
 hq,Z,d=_ab
 O=data["qkv"].device
 F=torch.empty((N,Z,splits,I*hq//Z,d),dtype=torch.float32,device=O)
 V=torch.empty(F.shape[:4],dtype=torch.float32,device=O)
 Q=torch.empty(F.shape[:4],dtype=torch.float32,device=O)
 ag=torch.empty((N,I,hq*d),dtype=torch.bfloat16,device=O)
 return F,V,Q,ag
def _ii(data,key):
 L,I,Q,_,_,N,O=key[:7]
 F=data["config"]
 V=I+L-1 if I else data["page_table"].shape[1]*F["page_size"]
 return((F["num_q_heads"],F["num_kv_heads"],F["head_dim"])==_ab and F["page_size"]==Q and F["q_len"]==L and F["window"]==I and bool(F["rope_theta"])==bool(I)and N*O>=V and F["batch"]*N<=_ad*_ae and F["batch"]<=BK)
def _Ax():
 I={}
 for(L,F),(N,O,V,Y,Z,*Q)in _rA.items():
  I[(L,F)]=_Cd(L,F,1,*_ab[:2],N,O,V,NWG=Y,NS=Z,**(Q[0]))
 return I
def _Bd(data):
 I=data["config"]
 F=_d1s_ol_TABLE.get((I["q_len"],I["window"]))if I["batch"]==1 else None
 if F is None or not _ii(data,F[1]):
  return _bk(data)
 return _Be(data,F,*_fY(data,F[1][5]))
def _C1(L,window,cfg,width):
 assert cfg["batch"]==1 and(L,window)in _d1s_ol_TABLE,("no one-launch instance",L,window,cfg["batch"])
 return _Bd
_r8=(1,2048,1,80001)
def _C0():
 I,F,N,O=_r8
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _C1(I,F,Q,O)
_oa=_aE("mul")
_n_=_aE("add")
_cp=BK*_c
_fW=float("-inf")
_mQ=1<<22
_mi=228*1024
_ki=4+4*96
@dsl_user_op
def _fL(addr:Int64,ok:Int32,other:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(addr,Int64),_i(ok,Int32),_i(other,Float32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t""@p ld.global.cg.f32 $0, [$1];\n\t}","=f,l,r,f",side_effects=True))
def _mj(sem):
 @dsl_user_op
 def f(addr:Int64,v:Int32,*,loc=None,ip=None)->Int32:
  return Int32(_r(T.i32(),[_i(addr,Int64),_i(v,Int32)],f"atom.{sem}.gpu.global.add.u32 $0, [$1], $2;","=r,l,r",side_effects=True))
 return f
def _gb(sem):
 @dsl_user_op
 def f(addr:Int64,v:Int32,*,loc=None,ip=None):
  _r(None,[_i(addr,Int64),_i(v,Int32)],f"red.{sem}.gpu.global.add.u32 [$0], $1;","l,r",side_effects=True)
 return f
def _yp(sem):
 @dsl_user_op
 def f(addr:Int64,old:Int32,*,loc=None,ip=None):
  _r(None,[_i(addr,Int64),_i(old,Int32)],"{\n\t.reg .pred p;\n\t.reg .b32 v, x, i;\n\tmov.b32 i, 0;\n"f"OL_SPIN:\n\tld.{sem}.gpu.global.b32 v, [$0];\n\txor.b32 x, v, $1;\n\t""and.b32 x, x, 0x80000000;\n\tsetp.ne.b32 p, x, 0;\n\t@p bra.uni OL_DONE;\n\tadd.s32 i, i, 1;\n\t"f"setp.lt.s32 p, i, {_mQ};\n\t@p bra.uni OL_SPIN;\n\ttrap;\nOL_DONE:\n\t}}","l,r",side_effects=True)
 return f
_jK=_mj("release")
_kj=_gb("release")
_ly=_yp("acquire")
@dsl_user_op
def _oD(n:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(n,Int32)],"{\n\t.reg .b32 c;\n\tmov.b32 c, 0x80000001;\n\tsub.s32 $0, c, $1;\n\t}","=r,r"))
def _yo(w,sn:Float32,cs:Float32,t:Int32,ROPE:cutlass.Constexpr):
 x=[]
 for i in range(8):
  Y,V=_bc(w[i])
  x+=[Y,V]
 I=[(x[4*m]*x[4*m]+x[4*m+1]*x[4*m+1])+(x[4*m+2]*x[4*m+2]+x[4*m+3]*x[4*m+3])for m in range(4)]
 F=[I[m]+_f(I[m],Int32(1))for m in range(4)]
 Q=(F[0]+F[2])+(F[1]+F[3])
 ss=Q+_f(Q,Int32(2))
 Z=_bf(_n_(ss*Float32(1.0/BK),Float32(_at)))
 n=[_oa(v,Z)for v in x]
 y=n
 return y
@cute.jit
def _pk(w,sn:Float32,cs:Float32,ks:Float32,vs:Float32,krow:Int64,vrow:Int64,slot:Int32,kk:Int32,lane:Int32,ROPE:cutlass.Constexpr,VOFF:cutlass.Constexpr=_cp):
 c=lane&7
 x=[]
 for i in cutlass.range_constexpr(4):
  lo,hi=_bc(w[i])
  x+=[lo,hi]
 Q=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  Q=Q+_f(Q,Int32(4>>m))
 r=_bf(_n_(Q*Float32(1.0/BK),Float32(_at)))
 n=[_oa(v,r)for v in x]
 y=n
 V=y
 if lane<16:
  rk=_bm(ks)
  q=[_b_(v,ks,rk)for v in V]
  N,O=_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7])
  _al(krow+Int64(lane*8),N,O)
  _bO(slot+((((lane>>1)^(kk&7))<<4)+(lane&1)*8),N,O)
 else:
  rv=_bm(vs)
  q=[_b_(v,vs,rv)for v in x]
  N,O=_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7])
  Y=lane-16
  _al(vrow+Int64(Y*8),N,O)
  _bO(slot+VOFF+((((Y>>1)^(kk&7))<<4)+(Y&1)*8),N,O)
@cute.jit
def _lf(tile:Int32,ring:Int32,mbar:Int32,kc:Int64,vc:Int64,rows,t:Int32,SST:cutlass.Constexpr=2*_cp,VOFF:cutlass.Constexpr=_cp):
 st=ring+tile*SST
 V=t&7
 O=t>>3
 F=st+O*_c+((V^(O&7))<<4)
 for i in cutlass.range_constexpr(4):
  I=rows[i]
  N=_U(Int32(I>=0),Int32(16),Int32(0))
  Q=Int64(cutlass.max(I,Int32(0)))*_c+V*16
  Y=Int32(I!=_dn)
  _bS(F+16*i*_c,kc+Q,N,Y)
  _bS(F+16*i*_c+VOFF,vc+Q,N,Y)
 _Y(mbar+tile*8)
@cute.jit
def _ww(srows:Int32,tt:Int32,c0:Int32,lim:Int32,limn:Int32,kq:Int32,P:cutlass.Constexpr):
 F=[]
 for i in cutlass.range_constexpr(4):
  I=c0+(tt*BK+16*i)+kq
  v=_n(srows+(tt*BK+16*i+kq)*4)
  F.append(_U(Int32(I<lim),v,_U(Int32(I<limn),Int32(_dn),Int32(-1))))
 return F
@cute.jit
def _xw(src:Int32,dst:Int32,lane:Int32,VOFF:cutlass.Constexpr=_cp):
 F=(lane&15)*8
 a,c=_ey(src+(lane>>4)*128+F)
 _bO(dst+(lane>>4)*VOFF+F,a,c)
@cute.jit
def _hF(stg:Int32,nt:Int32,ntiles:Int32,grp:Int32,w4:Int32,seq:Int32,c0:Int32,nrow:Int32,ring:Int32,lane:Int32,mbar:Int32,kc:Int64,vc:Int64,srows:Int32,lim:Int32,limn:Int32,kq:Int32,t128:Int32,P:cutlass.Constexpr,SST:cutlass.Constexpr,VOFF:cutlass.Constexpr):
 if(nt<ntiles)&(grp==0):
  if((seq-c0)>>6==nt)&(w4==0):
   _xw(nrow,ring+stg*SST+((seq-c0)&63)*_c,lane,VOFF)
   _j()
  _lf(stg,ring,mbar,kc,vc,_ww(srows,nt,c0,lim,limn,kq,P),t128,SST,VOFF)
@cute.jit
def _Cb(NAMED:cutlass.Constexpr):
 cute.arch.barrier(barrier_id=1,number_of_threads=_c)
@cute.jit
def _Aw(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mOut:cute.Tensor,g01,g23,vs:Float32,b:Int32,row0:Int32,ns:Int32,red:Int32,tid:Int32,L:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,SL:cutlass.Constexpr,NAMED:cutlass.Constexpr=False):
 G=HQ//HKV
 M=L*G
 K=(SPLITS+SL-1)//SL
 aj=SL//4
 ag=tid>>3
 dg=tid&7
 ae=ag%SL
 Z=row0+ag//SL
 hq=Z%HQ
 j=Z//HQ
 r=j*G+hq%G
 am=hq//G
 Y=((b*HKV+am)*SPLITS+ae)*M+r
 V=_g(mM)+Int64(Y)*4
 Q=_g(mL)+Int64(Y)*4
 N=_g(mO)+(Int64(Y)*BK+4*dg)*4
 O=Float32(_fW)
 ah=Float32(0.0)
 ms,ls,os=[],[],[]
 for k in cutlass.range_constexpr(K):
  F=Int32(ae+k*SL<ns)
  I=Int64(k*SL*M)
  ms.append(_fL(V+I*4,F,O))
  ls.append(_fL(Q+I*4,F,ah))
  os.append(list(_bp(N+I*(BK*4),F))+list(_bp(N+I*(BK*4)+128,F)))
 g=list(_t(g01[0]))+list(_t(g01[1]))+list(_t(g23[0]))+list(_t(g23[1]))
 _vM(mOut,ms,ls,os,[_bG(x)for x in g],vs,b,Z,red,tid,dg,L,HQ,K,aj,NAMED)
def _mk(m,l,a,m2,l2,a2):
 F=cute.arch.fmax(m,m2)
 I=_W(F)
 s=_ay(m-I)
 N=_ay(m2-I)
 return F,l*s+l2*N,[a[i]*s+a2[i]*N for i in range(len(a))]
@cute.jit
def _vM(mOut:cute.Tensor,ms,ls,os,sg,vs:Float32,b:Int32,row:Int32,red:Int32,tid:Int32,dg:Int32,L:cutlass.Constexpr,HQ:cutlass.Constexpr,K:cutlass.Constexpr,WPR:cutlass.Constexpr,NAMED:cutlass.Constexpr):
 O=Float32(_fW)
 N=Float32(0.0)
 V=tid>>5
 ae=tid&31
 m=_dh(ms)
 mu=_W(m)
 F=[N]*8
 I=N
 for k in cutlass.range_constexpr(K):
  ag=ms[k]>O
  wk=_ay(cute.arch.fmax(ms[k]-mu,O))
  I=I+wk*Float32(cutlass.select_(ag,ls[k],N))
  for i in cutlass.range_constexpr(8):
   F[i]=F[i]+wk*Float32(cutlass.select_(ag,os[k][i],N))
 for Q in(8,16):
  m,I,F=_mk(m,I,F,_f(m,Int32(Q)),_f(I,Int32(Q)),[_f(F[i],Int32(Q))for i in range(8)])
 ro=red+16+(V*96+dg*12)*4
 if ae<8:
  _b3(ro,m,I,F[0],F[1])
  _b3(ro+16,F[2],F[3],F[4],F[5])
  _b3(ro+32,F[6],F[7],N,N)
 _Cb(NAMED)
 w0=(V//WPR)*WPR
 if V==w0:
  for w in cutlass.range_constexpr(1,WPR):
   aq=red+16+((w0+w)*96+dg*12)*4
   v=[_aN(x)for j in range(3)for x in _c4(aq+16*j)]
   m,I,F=_mk(m,I,F,v[0],v[1],v[2:10])
  an=vs*_dK(I)
  o=[_a9(F[i]*an)for i in range(8)]
  Z=o[0]*o[0]
  for i in cutlass.range_constexpr(1,8):
   Z=cute.math.fma(o[i],o[i],Z)
  for Q in(4,2,1):
   Z=Z+_f(Z,Int32(Q))
  am=_bf(cute.math.fma(Z,1.0/BK,_at))
  y=[(o[i]*am)*sg[i]for i in range(8)]
  if ae<8:
   ah=_g(mOut)+((Int64(b)*(L*HQ)+row)*BK+4*dg)*2
   _al(ah,_v(y[0],y[1]),_v(y[2],y[3]))
   _al(ah+64,_v(y[4],y[5]),_v(y[6],y[7]))
_et=20*32*4
@cute.jit
def _pl(tiled_mma:cute.TiledMma,acc0:cute.Tensor,acc1:cute.Tensor,tCrK:cute.Tensor,tCrQ:cute.Tensor,stg:Int32,hh:Int32,vst:Int32,kt:Int32,c1:Int32,o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,sl2:Float32,w4:Int32,lane:Int32,FIRST:cutlass.Constexpr):
 g=lane>>2
 warpgroup.fence()
 _em(tiled_mma,acc0,tCrK,tCrQ,hh,stg)
 _em(tiled_mma,acc1,tCrK,tCrQ,hh,stg+1)
 warpgroup.commit_group()
 a0=_cI(vst,hh,w4,lane)
 a1=_cI(vst+_cp,hh,w4,lane)
 warpgroup.wait_group(0)
 I=[acc0[e]for e in range(4)]+[acc1[e]for e in range(4)]
 k0=kt+16*w4+g
 for s in cutlass.range_constexpr(2):
  for v1 in cutlass.range_constexpr(2):
   ok=Int32(k0+64*s+8*v1<c1)
   for v0 in cutlass.range_constexpr(2):
    I[4*s+2*v1+v0]=_bj(ok,I[4*s+2*v1+v0])
 Y=[]
 F=[]
 for c in cutlass.range_constexpr(2):
  V=_N(_N(I[c],I[2+c]),_N(I[4+c],I[6+c]))
  for ap in(4,8,16):
   V=_N(V,_f(V,Int32(ap)))
  if const_expr(FIRST):
   wm[c]=V*sl2
   Y.append(Float32(0.0)-_W(V*sl2))
  else:
   O=wm[c]
   N=_N(O,V*sl2)
   Q=_W(N)
   F.append(_ay(O-Q))
   wm[c]=N
   Y.append(Float32(0.0)-Q)
 ah=Float32(0.0)
 d=[[ah]*4 for _ in range(4)]
 dl=[ah]*4
 if const_expr(not FIRST):
  if _aC(_ie(F[0],F[1]))!=0:
   for e in cutlass.range_constexpr(16):
    o[e]=o[e]*F[e&1]
   for c in cutlass.range_constexpr(2):
    wl[c]=wl[c]*F[c]
  d=[[o[4*i+e]for e in range(4)]for i in range(4)]
  dl=[wl[0],wl[1],wl[0],wl[1]]
 aa=[a0,a1]
 for s in cutlass.range_constexpr(2):
  b0=_bJ(_bY(I[4*s],I[4*s+1],sl2,Y[0],Y[1]))
  b1=_bJ(_bY(I[4*s+2],I[4*s+3],sl2,Y[0],Y[1]))
  a=aa[s]
  for i in cutlass.range_constexpr(4):
   d[i]=_bh(a[i],b0,b1,d[i])
  dl=_bh([Int32(_eG)]*4,b0,b1,dl)
 for i in cutlass.range_constexpr(4):
  for e in cutlass.range_constexpr(4):
   o[4*i+e]=d[i][e]
 wl[0]=dl[0]
 wl[1]=dl[1]
@cute.jit
def _t8(o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,xh:Int32):
 w=[[_aN(x)for j in range(5)for x in _c4(xh+s*_et+16*j)]for s in range(3)]
 for c in cutlass.range_constexpr(2):
  V=[w[s][16+c]for s in range(3)]
  I=_N(_N(wm[c],V[0]),_N(V[1],V[2]))
  N=_W(I)
  Z=_ay(wm[c]-N)
  a=[_ay(V[s]-N)for s in range(3)]
  for i in cutlass.range_constexpr(8):
   e=2*i+c
   O=o[e]*Z
   for s in cutlass.range_constexpr(3):
    O=O+w[s][e]*a[s]
   o[e]=O
  F=wl[c]*Z
  for s in cutlass.range_constexpr(3):
   F=F+w[s][18+c]*a[s]
  wl[c]=F
  wm[c]=I
@cute.jit
def _xx(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,prow:Int32,lane:Int32):
 g=lane>>2
 t=lane&3
 for c in cutlass.range_constexpr(2):
  N=prow+2*t+c
  I=_g(mO)+(Int64(N)*BK+8*g)*4
  _bx(I,o[c],o[4+c],o[8+c],o[12+c])
  _bx(I+16,o[2+c],o[6+c],o[10+c],o[14+c])
  if g==0:
   _f8(mM,mL,N,wm[c],wl[c])
def _vL(L,HQ,SPLITS):
 F=SPLITS*L*HQ*(BK*4+8)
 return _bl
@cute.kernel
def _zv(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mCtr:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,tiled_mma:cute.TiledMma,sK_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,MERGE:cutlass.Constexpr,PREFETCH:cutlass.Constexpr,PLANT:cutlass.Constexpr,NWG:cutlass.Constexpr,NS:cutlass.Constexpr,NRW:cutlass.Constexpr,WG1:cutlass.Constexpr):
 _H()
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 an=NS>0
 NT=(CHUNK+BK-1)//BK
 O=NS if const_expr(an)else NT
 aV=_c*NWG
 MT=1 if const_expr(L==1)else 2
 R=1 if const_expr(L==1)else 2
 M=L*_a
 W=(2*HQ+2*HKV)*BK
 aE=WINDOW>0
 bZ=MERGE==_dx
 a4=MERGE==_aV
 dh=(L*HQ)//SPLITS if const_expr(a4)else 1
 NH,SL=_g_(L,HQ,SPLITS)
 al,_,_=cute.arch.thread_idx()
 ag,b,_=cute.arch.block_idx()
 bE,nb,_=cute.arch.grid_dim()
 V=al>>5
 N=al&31
 g=N>>2
 t=N&3
 ah=al
 Y=Int32(0)
 if const_expr(NWG>1):
  ah=al&(_c-1)
  Y=V>>2
 h=V&1
 cK=(V>>1)&1
 aI=mPT.shape[1]
 bG=_g(mQKV)
 ak=cutlass.memory.SmemAllocator()
 aA=ak.allocate_array(Uint8,num_elems=O*2*_cp,byte_alignment=1024 if WG1 else 128)
 ae=aA.toint()
 aw=_cp if const_expr(WG1)else 2*_cp
 aj=O*_cp
 Q=ak.allocate_array(Int64,num_elems=O,byte_alignment=8).toint()
 ap=ak.allocate_array(Int32,num_elems=NT*BK,byte_alignment=16).toint()
 cH=ak.allocate_array(Float32,num_elems=_mR(MERGE,SL),byte_alignment=16).toint()
 ay=ak.allocate_array(Int32,num_elems=4,byte_alignment=16).toint()
 xo=ae
 df=2*NWG-1
 xo=ak.allocate_array(Float32,num_elems=2*3*_et//4,byte_alignment=16).toint()
 bY=ay
 bF=aA
 bF=ak.allocate_array(Uint8,num_elems=_a*_c,byte_alignment=1024)
 bY=bF.toint()
 az=ay
 if const_expr(an):
  az=ak.allocate_array(Uint8,num_elems=2*_c,byte_alignment=16).toint()
 xs=ay
 di=ay
 cN=PLANT in("trace","tracenc")
 au=PLANT=="tracenc"
 ts=[]
 dj=ay
 n=_ev(_g(mLen)+Int64(b)*4)
 aG=Int32(1)
 b9=Int32(1)
 if const_expr(L==1):
  aG=Int32(V<2)
  b9=aG|Int32(V==NRW)
 qw=[]
 c6=[]
 for i in cutlass.range_constexpr(MT):
  for r in cutlass.range_constexpr(R):
   j=0 if const_expr(L==1)else 2*(2*cK+i)+r
   cJ=bG+((Int64(b*L+j)*W+(h*_a+g)*BK+4*t)*2)
   aY=[]
   for m in cutlass.range_constexpr(4):
    a,c=_b7(cJ+32*m,aG)
    aY+=[a,c]
   qw.append(aY)
 NR=1 if const_expr(L==1)else 2
 aO=Int32(1)
 if const_expr(L==1):
  aO=Int32(V==NRW)
 nw,bC=[],[]
 for u in cutlass.range_constexpr(NR):
  j=0 if const_expr(L==1)else 2*V+u
  nw.append(_gD(bG+(Int64(b*L+j)*W+HQ*BK+N*8)*2,aO))
  bC.append(_cc(_g(mLoc)+Int64(b*L+j)*8,aO))
 ks=_bo(_g(mKs))
 vs=_bo(_g(mVs))
 aP=Int32(0)
 am=Int32(1)
 if const_expr(not bZ):
  aP=cutlass.min(ag,Int32(NH-1))*(L*HQ//NH)
  am=Int32(ag<NH)
 bB=aP+(ah>>3)//SL
 a6=a4 and WG1>0
 bd=bG+(Int64(b*L+bB//HQ)*W+(HQ+2*HKV)*BK+(bB%HQ)*BK+(8 if const_expr(a6)else 4)*(ah&7))*2
 bh=am&Int32(al<_c)
 cB=_b7(bd,bh)
 cC=_b7(bd+(8 if const_expr(a6)else 64),bh)
 aZ=_g(mPT)+Int64(b)*Int64(aI)*4
 kq=ah>>3
 bS=(NT*BK+aV-1)//aV
 Z=Int32(CHUNK)
 if const_expr(an):
  Z=((aI*P+SPLITS-1)//SPLITS+BK-1)//BK*BK
 aM=[]
 if const_expr(not aE):
  for u in cutlass.range_constexpr(bS):
   aK=u*aV+al
   aJ=ag*Z+aK
   ok=Int32(aJ<aI*P)&Int32(aK<Z)
   aM.append(_cH(aZ+Int64(aJ//P)*4,ok,Int32(-1)))
 if al==0:
  for i in cutlass.range_constexpr(O):
   _L(Q+i*8,Int32(_c))
  cute.arch.mbarrier_init_fence()
 aL=n-L
 bW=Int32(0)
 c0=bW+ag*Z
 c1=cutlass.min(n,c0+Z)
 ns=(n-bW+Z-1)//Z
 F=(cutlass.max(c1-c0,Int32(0))+BK-1)//BK
 aB=1 if const_expr(WG1 and an)else NWG
 bR=(O+aB-1)//aB
 ig=cutlass.min(Y,Int32(aB-1))
 bi=Int32(Y<aB)
 bX=[]
 for u in cutlass.range_constexpr(bS):
  aK=u*aV+al
  _r0(ap+aK*4,aM[u],Int32(aK<NT*BK))
 cute.arch.barrier()
 for k in cutlass.range_constexpr(bR):
  tt=cutlass.min(ig+k*aB,Int32(NT-1))
  for i in cutlass.range_constexpr(4):
   bX.append(_n(ap+(tt*BK+16*i+kq)*4))
 kc=_g(mK)
 vc=_g(mV)
 aW=cutlass.min(aL,c1)
 aF=cutlass.min(n,c1)
 for k in cutlass.range_constexpr(bR):
  tt=ig+k*aB
  if(tt<F)&(bi!=0):
   bH=[]
   for i in cutlass.range_constexpr(4):
    aJ=c0+(tt*BK+16*i)+kq
    v=bX[k*4+i]
    bH.append(_U(Int32(aJ<aW),v,_U(Int32(aJ<aF),Int32(_dn),Int32(-1))))
   _lf(tt,ae,Q,kc,vc,bH,ah,aw,aj)
 qa=cute.make_rmem_tensor((MT*16,),Int32)
 sn=[Float32(0.0)]*(MT*R)
 cs=[Float32(0.0)]*(MT*R)
 if aG!=0:
  y=_yo(qw[0],sn[0],cs[0],t,aE)
  for m in cutlass.range_constexpr(4):
   _x(bY+g*_c+(((4*h+m)^g)<<4)+4*t,_O(y[4*m],y[4*m+1],y[4*m+2],y[4*m+3]))
  _j()
 if const_expr(R==1):
  for m in cutlass.range_constexpr(4):
   qa[m*4+1]=Int32(0)
   qa[m*4+3]=Int32(0)
 for u in cutlass.range_constexpr(NR):
  j=0 if const_expr(L==1)else 2*V+u
  p=aL+j
  cj=Int32(V==NRW)&Int32(p>=c0)&Int32(p<c1)
  bJ=sn[0]
  a9=cs[0]
  if cj!=0:
   kk=p-c0
   cf=ae+(kk>>6)*aw+(kk&63)*_c
   aX=bC[u]*(HKV*BK)
   if(kk>>6)>=NS:
    _pk(nw[u],bJ,a9,ks,vs,_g(mK)+aX,_g(mV)+aX,az,kk&7,N,aE,_c)
   else:
    _pk(nw[u],bJ,a9,ks,vs,_g(mK)+aX,_g(mV)+aX,cf,kk&7,N,aE,aj)
   if const_expr(WG1):
    _j()
 bI=scale_log2*ks
 cute.arch.barrier()
 o=cute.make_rmem_tensor((MT*8*R*2,),Float32)
 ol=cute.make_rmem_tensor((MT*R,),Float32)
 b7=cute.make_rmem_tensor((MT*R,),Float32)
 for k in cutlass.range_constexpr(MT*8*R*2):
  o[k]=Float32(0.0)
 for k in cutlass.range_constexpr(MT*R):
  ol[k]=Float32(0.0)
  b7[k]=Float32(_fW)
 wo=cute.make_rmem_tensor((16,),Float32)
 wl=cute.make_rmem_tensor((2,),Float32)
 wm=cute.make_rmem_tensor((2,),Float32)
 w4=V&3
 for k in cutlass.range_constexpr(16):
  wo[k]=Float32(0.0)
 for c in cutlass.range_constexpr(2):
  wl[c]=Float32(0.0)
  wm[c]=Float32(_fW)
 sK=cute.make_tensor(cute.recast_ptr(aA,sK_layout.inner,dtype=_u),sK_layout.outer)
 sQ=cute.make_tensor(cute.recast_ptr(bF,sQ_layout.inner,dtype=_u),sQ_layout.outer)
 aC=tiled_mma.get_slice(ah)
 aQ=aC.make_fragment_A(aC.partition_A(sK))
 aR=aC.make_fragment_B(aC.partition_B(sQ))
 a7=cute.make_rmem_tensor(aC.partition_shape_C((BK,_a)),Float32)
 I=Int32(0)
 aq=Int32(0)
 br=Int32(0)
 if const_expr(WG1==2):
  a8=cute.make_rmem_tensor(aC.partition_shape_C((BK,_a)),Float32)
  bD=F>>1
  if bD>0:
   _h(Q,Int32(0))
   _h(Q+8,Int32(0))
   if const_expr(not au):
    _pl(tiled_mma,a7,a8,aQ,aR,Int32(0),Y,ae+aj,c0,c1,wo,wl,wm,bI,w4,N,True)
   if const_expr(an):
    if F>NS:
     cute.arch.barrier()
     for e in cutlass.range_constexpr(2):
      _hF(Int32(e),Int32(e+NS),F,Y,w4,aL,c0,az,ae,N,Q,kc,vc,ap,aW,aF,kq,ah,P,aw,aj)
   I=Int32(2%O)
   aq=Int32(2//O)
  for ip in cutlass.range(cutlass.max(bD-1,Int32(0)),unroll=1):
   it=2*ip+2
   _h(Q+I*8,aq)
   _h(Q+(I+1)*8,aq)
   if const_expr(not au):
    _pl(tiled_mma,a7,a8,aQ,aR,I,Y,ae+aj+I*aw,c0+it*BK,c1,wo,wl,wm,bI,w4,N,False)
   if const_expr(an):
    if F>NS:
     cute.arch.barrier()
     for e in cutlass.range_constexpr(2):
      _hF(I+e,it+e+NS,F,Y,w4,aL,c0,az,ae,N,Q,kc,vc,ap,aW,aF,kq,ah,P,aw,aj)
   I=I+2
   if I>=O:
    I=I-O
    aq=aq^1
  br=2*bD
 for j in cutlass.range(F-br,unroll=1):
  it=br+j
  _h(Q+I*8,aq)
  if const_expr(not au):
   _kr(tiled_mma,a7,aQ,aR,I,Y,ae+aj+I*aw,c0+it*BK,c1,wo,wl,wm,bI,w4,N)
  if const_expr(an):
   if F>NS:
    cute.arch.barrier()
    _hF(I,it+NS,F,Y,w4,aL,c0,az,ae,N,Q,kc,vc,ap,aW,aF,kq,ah,P,aw,aj)
  I=I+1
  if I>=O:
   I=I-O
   aq=aq^1
 c5=((b*HKV+h)*SPLITS+ag)*M
 xh=xo+Y*(3*_et)+N*80
 if w4!=0:
  _hT(wo,wl,wm,xh+(w4-1)*_et)
  cute.arch.barrier_arrive(barrier_id=2+Y,number_of_threads=_c)
 else:
  cute.arch.barrier(barrier_id=2+Y,number_of_threads=_c)
 if F>0:
  if w4==0:
   _t8(wo,wl,wm,xh)
   _xx(mO,mM,mL,wo,wl,wm,((b*HKV+Y)*SPLITS+ag)*M,N)
 if const_expr(PLANT!="early"and not a4):
  cute.arch.barrier()
 ba=_g(mCtr)
 if al==0:
  bT=_U(Int32(ag==0)&Int32(b==0),_oD(bE*nb),Int32(1))
  if am!=0:
   cE=_jK(ba,bT)
   if const_expr(PLANT!="nowait"):
    _ly(ba,cE)
  else:
   _kj(ba,bT)
 cute.arch.barrier()
 if(am!=0)&(al<_c):
  _Aw(mO,mM,mL,mOut,cB,cC,vs,b,aP,ns,cH,al,L,HQ,HKV,SPLITS,SL,NWG>1)
def _mR(MERGE,SL):
 return _ki
def _mS(L,CHUNK,NWG=1,MERGE=None,SPLITS=1,NS=0,WG1=0):
 I=(CHUNK+BK-1)//BK
 F=NS or I
 O=2*3*_et+2*1024
 N=_g_(L,2*_a,SPLITS)[1]
 return(F*2*_cp+F*8+I*BK*4+2*_c+_mR(MERGE,N)*4+16+(O)+16*len(_e7)+(0)+512+(1024))
@cute.jit
def _zw(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mCtr:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,stream,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,MERGE:cutlass.Constexpr,PREFETCH:cutlass.Constexpr,PLANT:cutlass.Constexpr,NWG:cutlass.Constexpr,NS:cutlass.Constexpr,NRW:cutlass.Constexpr,WG1:cutlass.Constexpr):
 Q={"cluster":[SPLITS,1,1]}if const_expr(MERGE==_aV)else{}
 K=cute.nvgpu.OperandMajorMode.K
 N=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(BK,_a))
 O=warpgroup.SmemLayoutAtomKind
 F=cute.tile_to_shape(warpgroup.make_smem_layout_atom(O.K_SW128,_u),(BK,_c,NS or(CHUNK+BK-1)//BK),(0,1,2))
 I=cute.tile_to_shape(warpgroup.make_smem_layout_atom(O.K_SW128,_u),(_a,_c),(0,1))
 _zv(mQKV,mPos,mLoc,mLen,mPT,mKs,mVs,mK,mV,mO,mM,mL,mCtr,mOut,scale_log2,theta,N,F,I,L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,NWG,NS,NRW,WG1).launch(use_pdl=True,grid=(SPLITS,mLen.shape[0],1),block=(_c*NWG,1,1),smem=_mS(L,CHUNK,NWG,MERGE,SPLITS,NS,WG1),stream=stream,**Q,min_blocks_per_mp=_ae,preferred_smem_carveout=100)
_hk={}
_fo={}
_hj=None
def _oC():
 global _hj
 if _hj is None:
  _hj=torch.zeros(_o,dtype=torch.int32,device="cuda")
  torch.cuda.synchronize()
 return _hj
def _r7(key):
 if key not in _fo:
  _fo[key]=len(_fo)*BK
  assert _fo[key]+BK<=_o
 return _fo[key]
def _Cc(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE=None,PREFETCH=1,PLANT=None,NWG=1,NS=0,NRW=0,WG1=0):
 MERGE=MERGE or _vL(L,HQ,SPLITS)
 F=(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,NWG,NS,NRW,WG1)
 if F not in _hk:
  assert L in(1,8)and HKV==2 and HQ==_a*HKV and WINDOW in(0,2048)and P>=1,F
  assert MERGE in(_dx,_bl,_aV)and PLANT in _lg and PREFETCH in(0,1),F
  assert 0<=NRW<4 and(L==1 or NRW==0),F
  assert WG1==0 or(L==1 and NWG==2 and MERGE in(_bl,_aV)),F
  assert WG1 in(0,1,2)and(WG1!=2 or NS%2==0),F
  assert MERGE==_bl or L*HQ==16,"the last arriver and the cluster merge one 16-row pass"
  assert MERGE!=_aV or(L==1 and SPLITS in(4,8,16)),F
  if MERGE==_bl:
   _g_(L,HQ,SPLITS)
  assert NWG in(1,2,4)and(NWG==1 or L==1),F
  assert NS==0 or(WINDOW==0 and L==1 and NS%NWG==0 and 2*NWG<=NS<(CHUNK+63)//64),F
  Z=_mS(L,CHUNK,NWG,MERGE,SPLITS,NS,WG1)
  assert SPLITS<=_ad*_ae,(F,"the grid must fit in one wave")
  assert _ae*(Z+_aY)<=_mi,(F,Z)
  assert _ae*_c*NWG*128<=_fM
  M,D=L*_a,BK
  N,Y,I,Q,ag=(cute.sym_int()for _ in range(5))
  W=(2*HQ+2*HKV)*D
  O=(I,HKV,SPLITS,M,D)
  _hk[F]=cute.compile(_zw,_m(BFloat16,(N,W),(W,1)),_m(Int64,(N,),(1,)),_m(Int64,(N,),(1,)),_m(Int32,(I,),(1,)),_m(Int32,(I,Q),(Q,1)),_m(Float32,(1,),(1,)),_m(Float32,(1,),(1,)),_m(Uint8,(Y,HKV*D),(HKV*D,1)),_m(Uint8,(Y,HKV*D),(HKV*D,1)),_m(Float32,O,(HKV*SPLITS*M*D,SPLITS*M*D,M*D,D,1)),_m(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_m(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_m(Int32,(ag,),(1,),align=4),_m(BFloat16,(I,L,HQ*D),(L*HQ*D,HQ*D,1)),Float32(0.0),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,NWG,NS,NRW,WG1,options="--enable-tvm-ffi")
  _r7(F)
 return _hk[F],F
_ry=math.log2(math.e)
_rx={(1,0):(126,1344,None,2,6,dict(NRW=2,WG1=2)),}
def _Bc(data,inst,part_o,part_m,part_l,out,ctr=None):
 V,Q=inst
 F=data["config"]
 Z,O,d=_ab
 N=F["batch"]*F["q_len"]
 if ctr is None:
  assert Q[9]not in("trace","tracenc"),"a trace launch writes stamps past its counters: pass its own ctr"
  I=_r7(Q)
  ctr=_oC()[I:I+BK]
 V(data["qkv"].contiguous().view(N,-1),data["positions"],data["cache_loc"],data["cache_seqlens"],data["page_table"],data["k_scale"].view(1),data["v_scale"].view(1),data["k_cache"].view(torch.uint8).view(-1,O*d),data["v_cache"].view(torch.uint8).view(-1,O*d),part_o,part_m,part_l,ctr,out,F["sm_scale"]*F["qk_scale_factor"]*_ry,float(F["rope_theta"]))
 return out
def _Av():
 I={}
 for(L,F),(N,O,V,Y,Z,*Q)in _rx.items():
  I[(L,F)]=_Cc(L,F,1,*_ab[:2],N,O,V,NWG=Y,NS=Z,**(Q[0]))
 return I
def _Bb(data):
 I=data["config"]
 F=_d1f_ol_TABLE.get((I["q_len"],I["window"]))if I["batch"]==1 else None
 if F is None or not _ii(data,F[1]):
  return _bk(data)
 return _Bc(data,F,*_fY(data,F[1][5]))
def _CZ(L,window,cfg,width):
 assert cfg["batch"]==1 and(L,window)in _d1f_ol_TABLE,("no one-launch instance",L,window,cfg["batch"])
 return _Bb
_r6=(1,0,1,80001)
def _CY():
 I,F,N,O=_r6
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _CZ(I,F,Q,O)
_cb=_aE("mul")
_hR=_aE("add")
_mO=_aE("sub")
_cx=BK*_c
_hi=float("-inf")
_kh=36*1024
_lw=228*1024
_mf=4+4*72
_ph=(None,"wrap","early","nowait","relaxed","trace","tracenc","cskew","cskewc","laskew","laskewc")
_fV=3000
@dsl_user_op
def _t6(*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[],"mov.u32 $0, %globaltimer_lo;","=r",side_effects=True))
@cute.jit
def _jH(ns:Int32):
 F=_t6()
 t=F
 while t-F<ns:
  t=_t6()
@dsl_user_op
def _iK(addr:Int64,ok:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*2),[_i(addr,Int64),_i(ok,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t""@p ld.global.L1::no_allocate.v2.u32 {$0, $1}, [$2];\n\t}","=r,=r,l,r",side_effects=True)
 return _au(F,Int32,2)
@dsl_user_op
def _vJ(addr:Int64,ok:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*4),[_i(addr,Int64),_i(ok,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t""mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t""@p ld.global.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];\n\t}","=r,=r,=r,=r,l,r",side_effects=True)
 return _au(F,Int32,4)
@dsl_user_op
def _t5(addr:Int64,off:int,ok:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(addr,Int64),_i(ok,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, -1;\n\t"f"@p ld.global.nc.b32 $0, [$1+{off}];\n\t}}","=r,l,r",side_effects=True))
@dsl_user_op
def _yi(dst:Int32,row:Int32,kb:Int64,vb:Int64,voff:int,*,loc=None,ip=None):
 _r(None,[_i(dst,Int32),_i(row,Int32),_i(kb,Int64),_i(vb,Int64)],"{\n\t.reg .pred p, q;\n\t.reg .b32 r, sz;\n\t.reg .b64 ka, va;\n\t""setp.ne.s32 p, $1, -2;\n\tsetp.ge.s32 q, $1, 0;\n\tmax.s32 r, $1, 0;\n\t""selp.b32 sz, 16, 0, q;\n\t""mad.wide.u32 ka, r, 128, $2;\n\tmad.wide.u32 va, r, 128, $3;\n\t""@p cp.async.cg.shared.global [$0], [ka], 16, sz;\n\t"f"@p cp.async.cg.shared.global [$0+{voff}], [va], 16, sz;\n\t}}","r,r,l,l",side_effects=True)
_fm=_di("acquire")
def _xt(w,sn:Float32,cs:Float32,t:Int32,ROPE:cutlass.Constexpr):
 x=[]
 for i in range(8):
  lo,hi=_bc(w[i])
  x+=[lo,hi]
 N=[(x[4*m]*x[4*m]+x[4*m+1]*x[4*m+1])+(x[4*m+2]*x[4*m+2]+x[4*m+3]*x[4*m+3])for m in range(4)]
 I=[N[m]+_f(N[m],Int32(1))for m in range(4)]
 s2=(I[0]+I[2])+(I[1]+I[3])
 ss=s2+_f(s2,Int32(2))
 rr=_bf(_hR(ss*Float32(1.0/BK),Float32(_at)))
 n=[_cb(v,rr)for v in x]
 y=n
 if const_expr(ROPE):
  y=[]
  for m in range(4):
   for e in range(2):
    Q=8*m+2*t+e
    s=_Z(sn,Q)
    V=_Z(cs,Q)
    Y,Z=n[4*m+2*e],n[4*m+2*e+1]
    y+=[_mO(_cb(Y,V),_cb(Z,s)),_hR(_cb(Y,s),_cb(Z,V))]
 return y
@cute.jit
def _xs(w,sn:Float32,cs:Float32,ks:Float32,vs:Float32,krow:Int64,vrow:Int64,slot:Int32,kk:Int32,lane:Int32,ROPE:cutlass.Constexpr,VOFF:cutlass.Constexpr=_cx):
 c=lane&7
 x=[]
 for i in cutlass.range_constexpr(4):
  lo,hi=_bc(w[i])
  x+=[lo,hi]
 Q=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  Q=Q+_f(Q,Int32(4>>m))
 r=_bf(_hR(Q*Float32(1.0/BK),Float32(_at)))
 n=[_cb(v,r)for v in x]
 y=n
 if const_expr(ROPE):
  y=[]
  for j in cutlass.range_constexpr(4):
   s=_Z(sn,c*4+j)
   Z=_Z(cs,c*4+j)
   e,o=n[2*j],n[2*j+1]
   y+=[_mO(_cb(e,Z),_cb(o,s)),_hR(_cb(e,s),_cb(o,Z))]
 V=y
 if lane<16:
  rk=_bm(ks)
  q=[_b_(v,ks,rk)for v in V]
  N,O=_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7])
  _al(krow+Int64(lane*8),N,O)
  _bO(slot+((((lane>>1)^(kk&7))<<4)+(lane&1)*8),N,O)
 else:
  rv=_bm(vs)
  q=[_b_(v,vs,rv)for v in x]
  N,O=_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7])
  Y=lane-16
  _al(vrow+Int64(Y*8),N,O)
  _bO(slot+VOFF+((((Y>>1)^(kk&7))<<4)+(Y&1)*8),N,O)
@cute.jit
def _jG(k:cutlass.Constexpr,ig:Int32,NIG:cutlass.Constexpr,ntiles:Int32,issuer:Int32,dseq:Int32,pts,ring:Int32,mbar:Int32,kb:Int64,vb:Int64,t128:Int32,SST:cutlass.Constexpr,VOFF:cutlass.Constexpr):
 N=ig+k*NIG
 if(N<ntiles)&(issuer!=0):
  F=[]
  for i in cutlass.range_constexpr(4):
   I=k*NIG*BK+16*i
   F.append(_U(Int32(dseq==I),Int32(_dn),pts[k*4+i]))
  _s3(N,ring,mbar,kb,vb,F,t128,SST,VOFF)
@cute.jit
def _s3(tile:Int32,ring:Int32,mbar:Int32,kb:Int64,vb:Int64,rows,t:Int32,SST:cutlass.Constexpr=2*_cx,VOFF:cutlass.Constexpr=_cx):
 O=ring+tile*SST
 N=t&7
 F=t>>3
 I=O+F*_c+((N^(F&7))<<4)
 for i in cutlass.range_constexpr(4):
  _yi(I+16*i*_c,rows[i],kb,vb,VOFF)
 _Y(mbar+tile*8)
_pg=(BK+2)*4
@cute.jit
def _s4(xs:Int32,mOut:cute.Tensor,g01,g23,vs:Float32,b:Int32,row:Int32,rloc:Int32,ns:Int32,lane:Int32,L:cutlass.Constexpr,HQ:cutlass.Constexpr,SPLITS:cutlass.Constexpr,RPC:cutlass.Constexpr,PERM:cutlass.Constexpr=False):
 q=lane>>3
 dg=lane&7
 N=Float32(_hi)
 O=Float32(0.0)
 ms,ls,os=[],[],[]
 for k in cutlass.range_constexpr((SPLITS+3)//4):
  s=q+4*k
  F=s<ns
  Y=xs+((cutlass.min(s,Int32(SPLITS-1))*RPC+rloc)*_aH)*4
  ms.append(cutlass.select_(F,_aa(Y+64*4),N))
  ls.append(cutlass.select_(F,_aa(Y+65*4),O))
  w=list(_c4(Y+16*dg))+list(_c4(Y+128+16*dg))
  os.append([cutlass.select_(F,_aN(x),O)for x in w])
 mx=_dh(ms)
 for V in(8,16):
  mx=cute.arch.fmax(mx,_f(mx,Int32(V)))
 Q=[O]*8
 I=O
 for k in cutlass.range_constexpr((SPLITS+3)//4):
  F=ms[k]>N
  wk=_ay(cute.arch.fmax(ms[k]-mx,N))
  I=I+wk*Float32(cutlass.select_(F,ls[k],O))
  for i in cutlass.range_constexpr(8):
   Q[i]=Q[i]+wk*Float32(cutlass.select_(F,os[k][i],O))
 for V in(8,16):
  I=I+_f(I,Int32(V))
  for i in cutlass.range_constexpr(8):
   Q[i]=Q[i]+_f(Q[i],Int32(V))
 ap=vs*_dK(I)
 o=[_a9(Q[i]*ap)for i in range(8)]
 ss=o[0]*o[0]
 for i in cutlass.range_constexpr(1,8):
  ss=cute.math.fma(o[i],o[i],ss)
 for V in(4,2,1):
  ss=ss+_f(ss,Int32(V))
 am=_bf(cute.math.fma(ss,1.0/BK,_at))
 gv=list(_t(g01[0]))+list(_t(g01[1]))+list(_t(g23[0]))+list(_t(g23[1]))
 y=[(o[i]*am)*_bG(gv[i])for i in range(8)]
 if q==0:
  aj=_g(mOut)+((Int64(b)*(L*HQ)+row)*BK+(8 if const_expr(PERM)else 4)*dg)*2
  _al(aj,_v(y[0],y[1]),_v(y[2],y[3]))
  _al(aj+(8 if const_expr(PERM)else 64),_v(y[4],y[5]),_v(y[6],y[7]))
_d4=20*32*4
@cute.jit
def _oB(tiled_mma:cute.TiledMma,acc0:cute.Tensor,acc1:cute.Tensor,tCrK:cute.Tensor,tCrQ:cute.Tensor,stg:Int32,hh:Int32,vst:Int32,kt:Int32,c1:Int32,o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,sl2:Float32,w4:Int32,lane:Int32,FIRST:cutlass.Constexpr):
 g=lane>>2
 warpgroup.fence()
 _em(tiled_mma,acc0,tCrK,tCrQ,hh,stg)
 _em(tiled_mma,acc1,tCrK,tCrQ,hh,stg+1)
 warpgroup.commit_group()
 a0=_cI(vst,hh,w4,lane)
 a1=_cI(vst+_cx,hh,w4,lane)
 warpgroup.wait_group(0)
 I=[acc0[e]for e in range(4)]+[acc1[e]for e in range(4)]
 k0=kt+16*w4+g
 for s in cutlass.range_constexpr(2):
  for v1 in cutlass.range_constexpr(2):
   ok=Int32(k0+64*s+8*v1<c1)
   for v0 in cutlass.range_constexpr(2):
    I[4*s+2*v1+v0]=_bj(ok,I[4*s+2*v1+v0])
 Y=[]
 F=[]
 for c in cutlass.range_constexpr(2):
  V=_N(_N(I[c],I[2+c]),_N(I[4+c],I[6+c]))
  for ap in(4,8,16):
   V=_N(V,_f(V,Int32(ap)))
  if const_expr(FIRST):
   wm[c]=V*sl2
   Y.append(Float32(0.0)-_W(V*sl2))
  else:
   O=wm[c]
   N=_N(O,V*sl2)
   Q=_W(N)
   F.append(_ay(O-Q))
   wm[c]=N
   Y.append(Float32(0.0)-Q)
 ah=Float32(0.0)
 d=[[ah]*4 for _ in range(4)]
 dl=[ah]*4
 if const_expr(not FIRST):
  if _aC(_ie(F[0],F[1]))!=0:
   for e in cutlass.range_constexpr(16):
    o[e]=o[e]*F[e&1]
   for c in cutlass.range_constexpr(2):
    wl[c]=wl[c]*F[c]
  d=[[o[4*i+e]for e in range(4)]for i in range(4)]
  dl=[wl[0],wl[1],wl[0],wl[1]]
 aa=[a0,a1]
 for s in cutlass.range_constexpr(2):
  b0=_bJ(_bY(I[4*s],I[4*s+1],sl2,Y[0],Y[1]))
  b1=_bJ(_bY(I[4*s+2],I[4*s+3],sl2,Y[0],Y[1]))
  a=aa[s]
  for i in cutlass.range_constexpr(4):
   d[i]=_bh(a[i],b0,b1,d[i])
  dl=_bh([Int32(_eG)]*4,b0,b1,dl)
 for i in cutlass.range_constexpr(4):
  for e in cutlass.range_constexpr(4):
   o[4*i+e]=d[i][e]
 wl[0]=dl[0]
 wl[1]=dl[1]
@cute.jit
def _tG(o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,xh:Int32):
 w=[[_aN(x)for j in range(5)for x in _c4(xh+s*_d4+16*j)]for s in range(3)]
 for c in cutlass.range_constexpr(2):
  V=[w[s][16+c]for s in range(3)]
  I=_N(_N(wm[c],V[0]),_N(V[1],V[2]))
  N=_W(I)
  Z=_ay(wm[c]-N)
  a=[_ay(V[s]-N)for s in range(3)]
  for i in cutlass.range_constexpr(8):
   e=2*i+c
   O=o[e]*Z
   for s in cutlass.range_constexpr(3):
    O=O+w[s][e]*a[s]
   o[e]=O
  F=wl[c]*Z
  for s in cutlass.range_constexpr(3):
   F=F+w[s][18+c]*a[s]
  wl[c]=F
  wm[c]=I
def _uU(L,HQ,SPLITS):
 F=SPLITS*L*HQ*(BK*4+8)
 return _dx if F<=_kh and L*HQ==16 else _bl
@cute.kernel
def _yj(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mCtr:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,tiled_mma:cute.TiledMma,sK_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,MERGE:cutlass.Constexpr,PREFETCH:cutlass.Constexpr,PLANT:cutlass.Constexpr,NWG:cutlass.Constexpr,NS:cutlass.Constexpr,NRW:cutlass.Constexpr,WG1:cutlass.Constexpr):
 _H()
 aK=NS>0
 NT=(CHUNK+BK-1)//BK
 N=NS if const_expr(aK)else NT
 bO=_c*NWG
 MT=1 if const_expr(L==1)else 2
 R=1 if const_expr(L==1)else 2
 M=L*_a
 W=(2*HQ+2*HKV)*BK
 aj=WINDOW>0
 cQ=MERGE==_dx
 aC=MERGE==_aV
 au=(L*HQ+SPLITS-1)//SPLITS
 NH,SL=_g_(L,HQ,SPLITS)
 aA,_,_=cute.arch.thread_idx()
 am,b,_=cute.arch.block_idx()
 cC,nb,_=cute.arch.grid_dim()
 F=aA>>5
 O=aA&31
 g=O>>2
 t=O&3
 ag=aA
 V=Int32(0)
 if const_expr(NWG>1):
  ag=aA&(_c-1)
  V=F>>2
 h=F&1
 cI=(F>>1)&1
 bN=mPT.shape[1]
 bD=_g(mQKV)
 Z=cutlass.memory.SmemAllocator()
 ay=Z.allocate_array(Uint8,num_elems=N*2*_cx,byte_alignment=1024 if WG1 else 128)
 ae=ay.toint()
 aD=_cx if const_expr(WG1)else 2*_cx
 ak=N*_cx
 Q=Z.allocate_array(Int64,num_elems=N,byte_alignment=8).toint()
 cO=Z.allocate_array(Int32,num_elems=NT*BK,byte_alignment=16).toint()
 dj=Z.allocate_array(Float32,num_elems=_mg(MERGE,SL),byte_alignment=16).toint()
 aw=Z.allocate_array(Int32,num_elems=4,byte_alignment=16).toint()
 xo=ae
 dh=2*NWG-1
 xo=Z.allocate_array(Float32,num_elems=2*3*_d4//4,byte_alignment=16).toint()
 bQ=aw
 bC=ay
 bC=Z.allocate_array(Uint8,num_elems=_a*_c,byte_alignment=1024)
 bQ=bC.toint()
 cZ=aw
 xs=aw
 aE=aw
 if const_expr(aC):
  xs=Z.allocate_array(Float32,num_elems=SPLITS*au*_aH,byte_alignment=16).toint()
  aE=Z.allocate_array(Int64,num_elems=1,byte_alignment=8).toint()
 cM=PLANT in("trace","tracenc")
 aq=PLANT=="tracenc"
 ts=[]
 dm=aw
 n=_ev(_g(mLen)+Int64(b)*4)
 aH=Int32(1)
 bB=Int32(1)
 if const_expr(L==1):
  aH=Int32(F<2)
  bB=aH|Int32(F==NRW)
 qw=[]
 bE=[]
 for i in cutlass.range_constexpr(MT):
  for r in cutlass.range_constexpr(R):
   j=0 if const_expr(L==1)else 2*(2*cI+i)+r
   qw.append(bD+((Int64(b*L+j)*W+(h*_a+g)*BK+4*t)*2))
   if const_expr(aj):
    bE.append(_cc(_g(mPos)+Int64(b*L+j)*8,bB))
 NR=1 if const_expr(L==1)else 2
 aP=Int32(1)
 if const_expr(L==1):
  aP=Int32(F==NRW)
 nw,bu=[],[]
 for u in cutlass.range_constexpr(NR):
  j=0 if const_expr(L==1)else 2*F+u
  nw.append(bD+(Int64(b*L+j)*W+HQ*BK+O*8)*2)
  bu.append(_cc(_g(mLoc)+Int64(b*L+j)*8,aP))
 ks=_bo(_g(mKs))
 vs=_bo(_g(mVs))
 az=Int32(0)
 a5=Int32(1)
 az=am*au
 ah=Int32(au)
 aO=az+cutlass.min(F,Int32(au-1))
 if const_expr((L*HQ)%SPLITS!=0):
  ah=cutlass.max(cutlass.min(Int32(au),Int32(L*HQ)-az),Int32(0))
  aO=az+cutlass.min(F,cutlass.max(ah-1,Int32(0)))
 aJ=aC and WG1>0
 bi=bD+(Int64(b*L+aO//HQ)*W+(HQ+2*HKV)*BK+(aO%HQ)*BK+(8 if const_expr(aJ)else 4)*(ag&7))*2
 aM=a5&Int32(aA<_c)
 if const_expr(aC):
  aM=Int32(F<ah)
 a7=_g(mPT)+Int64(b)*Int64(bN)*4
 kq=ag>>3
 df=(NT*BK+bO-1)//bO
 ap=Int32(CHUNK)
 cH=[]
 if aA==0:
  for i in cutlass.range_constexpr(N):
   _L(Q+i*8,Int32(_c))
  if const_expr(aC):
   _L(aE,Int32(1))
  cute.arch.mbarrier_init_fence()
 if const_expr(aC):
  _cV()
 if const_expr(aj):
  cute.arch.barrier()
 bG=n-L
 br=Int32(0)
 if const_expr(aj):
  br=cutlass.max(bG-(WINDOW-1),Int32(0))
 c0=br+am*ap
 c1=cutlass.min(n,c0+ap)
 ns=(n-br+ap-1)//ap
 Y=(cutlass.max(c1-c0,Int32(0))+BK-1)//BK
 if const_expr(aC):
  if aA==0:
   _do(aE,ns*ah*_pg)
 an=1 if const_expr(WG1 and aK)else NWG
 aV=(N+an-1)//an
 ig=cutlass.min(V,Int32(an-1))
 ax=Int32(V<an)
 aG=c0+ig*BK+kq
 b5=c1-aG
 aL=bG-aG
 cD=a7+Int64(aG)*4
 aW=[]
 for k in cutlass.range_constexpr(aV):
  for i in cutlass.range_constexpr(4):
   bP=k*an*BK+16*i
   aW.append(_t5(cD,4*bP,Int32(bP<b5)))
 kc=_g(mK)
 vc=_g(mV)
 bh=Int64((ag&7)*16)
 kb=kc+bh
 vb=vc+bh
 LA=_b
 a9=WG1==2 and not aK and 0<LA<aV
 for k in cutlass.range_constexpr(LA if a9 else aV):
  _jG(k,ig,an,Y,ax,aL,aW,ae,Q,kb,vb,ag,aD,ak)
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 for qi in cutlass.range_constexpr(len(qw)):
  aX=[]
  for m in cutlass.range_constexpr(4):
   a,c=_iK(qw[qi]+32*m,aH)
   aX+=[a,c]
  qw[qi]=aX
 for u in cutlass.range_constexpr(len(nw)):
  nw[u]=_vJ(nw[u],aP)
 cn=_iK(bi,aM)
 cz=_iK(bi+(8 if const_expr(aJ)else 64),aM)
 qa=cute.make_rmem_tensor((MT*16,),Int32)
 sn=[Float32(0.0)]*(MT*R)
 cs=[Float32(0.0)]*(MT*R)
 if const_expr(aj):
  aN=_bm(cute.math.pow(theta,Float32(2*O)*Float32(1.0/BK)))
 for i in cutlass.range_constexpr(MT):
  for r in cutlass.range_constexpr(R):
   if const_expr(aj):
    sn[i*R+r],cs[i*R+r]=_dq(_cb(_cQ(bE[i*R+r]),aN))
 if aH!=0:
  y=_xt(qw[0],sn[0],cs[0],t,aj)
  for m in cutlass.range_constexpr(4):
   _x(bQ+g*_c+(((4*h+m)^g)<<4)+4*t,_O(y[4*m],y[4*m+1],y[4*m+2],y[4*m+3]))
  _j()
 if const_expr(R==1):
  for m in cutlass.range_constexpr(4):
   qa[m*4+1]=Int32(0)
   qa[m*4+3]=Int32(0)
 for u in cutlass.range_constexpr(NR):
  j=0 if const_expr(L==1)else 2*F+u
  p=bG+j
  b9=Int32(F==NRW)&Int32(p>=c0)&Int32(p<c1)
  b8=sn[0]
  bV=cs[0]
  if b9!=0:
   kk=p-c0
   b6=ae+(kk>>6)*aD+(kk&63)*_c
   bR=bu[u]*(HKV*BK)
   _xs(nw[u],b8,bV,ks,vs,_g(mK)+bR,_g(mV)+bR,b6,kk&7,O,aj,ak)
   if const_expr(WG1):
    _j()
 bH=scale_log2*ks
 cute.arch.barrier()
 o=cute.make_rmem_tensor((MT*8*R*2,),Float32)
 ol=cute.make_rmem_tensor((MT*R,),Float32)
 b3=cute.make_rmem_tensor((MT*R,),Float32)
 for k in cutlass.range_constexpr(MT*8*R*2):
  o[k]=Float32(0.0)
 for k in cutlass.range_constexpr(MT*R):
  ol[k]=Float32(0.0)
  b3[k]=Float32(_hi)
 wo=cute.make_rmem_tensor((16,),Float32)
 wl=cute.make_rmem_tensor((2,),Float32)
 wm=cute.make_rmem_tensor((2,),Float32)
 w4=F&3
 for k in cutlass.range_constexpr(16):
  wo[k]=Float32(0.0)
 for c in cutlass.range_constexpr(2):
  wl[c]=Float32(0.0)
  wm[c]=Float32(_hi)
 sK=cute.make_tensor(cute.recast_ptr(ay,sK_layout.inner,dtype=_u),sK_layout.outer)
 sQ=cute.make_tensor(cute.recast_ptr(bC,sQ_layout.inner,dtype=_u),sQ_layout.outer)
 aF=tiled_mma.get_slice(ag)
 aQ=aF.make_fragment_A(aF.partition_A(sK))
 aR=aF.make_fragment_B(aF.partition_B(sQ))
 ba=cute.make_rmem_tensor(aF.partition_shape_C((BK,_a)),Float32)
 I=Int32(0)
 al=Int32(0)
 bo=Int32(0)
 if const_expr(WG1==2):
  bd=cute.make_rmem_tensor(aF.partition_shape_C((BK,_a)),Float32)
  bz=Y>>1
  if bz>0:
   _h(Q,Int32(0))
   _h(Q+8,Int32(0))
   if const_expr(a9):
    if const_expr(PLANT in("laskew","laskewc")):
     if V==1:
      _jH(Int32(_fV))
    _jG(LA,ig,an,Y,ax,aL,aW,ae,Q,kb,vb,ag,aD,ak)
   if const_expr(not aq):
    _oB(tiled_mma,ba,bd,aQ,aR,Int32(0),V,ae+ak,c0,c1,wo,wl,wm,bH,w4,O,True)
   I=Int32(2%N)
   al=Int32(2//N)
  for ip in cutlass.range(cutlass.max(bz-1,Int32(0)),unroll=1):
   it=2*ip+2
   _h(Q+I*8,al)
   if const_expr(PLANT=="laskewc"):
    if(V==1)|(ip+1<LA):
     _h(Q+(I+1)*8,al)
   else:
    _h(Q+(I+1)*8,al)
   if const_expr(a9):
    for k in cutlass.range_constexpr(LA+1,aV):
     if ip+1+LA==k:
      if const_expr(PLANT in("laskew","laskewc")):
       if V==1:
        _jH(Int32(_fV))
      _jG(k,ig,an,Y,ax,aL,aW,ae,Q,kb,vb,ag,aD,ak)
   if const_expr(not aq):
    _oB(tiled_mma,ba,bd,aQ,aR,I,V,ae+ak+I*aD,c0+it*BK,c1,wo,wl,wm,bH,w4,O,False)
   I=I+2
   if I>=N:
    I=I-N
    al=al^1
  bo=2*bz
 for j in cutlass.range(Y-bo,unroll=1):
  it=bo+j
  _h(Q+I*8,al)
  if const_expr(not aq):
   _kr(tiled_mma,ba,aQ,aR,I,V,ae+ak+I*aD,c0+it*BK,c1,wo,wl,wm,bH,w4,O)
  I=I+1
  if I>=N:
   I=I-N
   al=al^1
 c6=((b*HKV+h)*SPLITS+am)*M
 xh=xo+V*(3*_d4)+O*80
 if w4!=0:
  _hT(wo,wl,wm,xh+(w4-1)*_d4)
  cute.arch.barrier_arrive(barrier_id=2+V,number_of_threads=_c)
 else:
  cute.arch.barrier(barrier_id=2+V,number_of_threads=_c)
 _e8()
 if Y>0:
  if w4==0:
   _tG(wo,wl,wm,xh)
   if const_expr(PLANT in("cskew","cskewc")):
    if(am&1)!=0:
     _jH(Int32(_fV))
   _kU(wo,wl,wm,xs,aE,am,V,O,au)
 di=_g(mCtr)
 if F<ah:
  if const_expr(PLANT not in("nowait","cskewc")):
   _fm(aE,Int32(0))
 if F<ah:
  _s4(xs,mOut,cn,cz,vs,b,az+F,F,ns,O,L,HQ,SPLITS,au,aJ)
  if const_expr(PLANT in("nowait","cskewc")):
   _fm(aE,Int32(0))
def _mg(MERGE,SL):
 return _mf
def _mh(L,CHUNK,NWG=1,MERGE=None,SPLITS=1,NS=0,WG1=0):
 I=(CHUNK+BK-1)//BK
 F=NS or I
 O=2*3*_d4+2*1024
 N=0
 return(F*2*_cx+F*8+I*BK*4+2*_c+_mg(MERGE,N)*4+16+(O)+16*len(_e7)+(SPLITS*((L*16+SPLITS-1)//SPLITS)*_aH*4+8)+512+(1024))
@cute.jit
def _yk(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mCtr:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,stream,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,MERGE:cutlass.Constexpr,PREFETCH:cutlass.Constexpr,PLANT:cutlass.Constexpr,NWG:cutlass.Constexpr,NS:cutlass.Constexpr,NRW:cutlass.Constexpr,WG1:cutlass.Constexpr):
 Q={"cluster":[SPLITS,1,1]}
 K=cute.nvgpu.OperandMajorMode.K
 N=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(BK,_a))
 O=warpgroup.SmemLayoutAtomKind
 F=cute.tile_to_shape(warpgroup.make_smem_layout_atom(O.K_SW128,_u),(BK,_c,NS or(CHUNK+BK-1)//BK),(0,1,2))
 I=cute.tile_to_shape(warpgroup.make_smem_layout_atom(O.K_SW128,_u),(_a,_c),(0,1))
 _yj(mQKV,mPos,mLoc,mLen,mPT,mKs,mVs,mK,mV,mO,mM,mL,mCtr,mOut,scale_log2,theta,N,F,I,L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,NWG,NS,NRW,WG1).launch(use_pdl=True,grid=(SPLITS,mLen.shape[0],1),block=(_c*NWG,1,1),smem=_mh(L,CHUNK,NWG,MERGE,SPLITS,NS,WG1),stream=stream,**Q,min_blocks_per_mp=_ae,preferred_smem_carveout=100)
_gC={}
_eN={}
_gB=None
def _nE():
 global _gB
 if _gB is None:
  _gB=torch.zeros(_o,dtype=torch.int32,device="cuda")
  torch.cuda.synchronize()
 return _gB
def _rw(key):
 if key not in _eN:
  _eN[key]=len(_eN)*BK
  assert _eN[key]+BK<=_o
 return _eN[key]
def _A_(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE=None,PREFETCH=1,PLANT=None,NWG=1,NS=0,NRW=0,WG1=0):
 MERGE=MERGE or _uU(L,HQ,SPLITS)
 F=(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,NWG,NS,NRW,WG1)
 if F not in _gC:
  assert L==1 and HKV==2 and HQ==_a*HKV and WINDOW in(0,2048)and P==1,F
  assert MERGE in(_dx,_bl,_aV)and PLANT in _ph and PREFETCH in(0,1),F
  assert 0<=NRW<4 and(L==1 or NRW==0),F
  assert WG1==0 or(L==1 and NWG==2 and MERGE in(_bl,_aV)),F
  assert WG1 in(0,1,2)and(WG1!=2 or NS%2==0),F
  assert MERGE==_bl or L*HQ==16,"the last arriver and the cluster merge one 16-row pass"
  assert MERGE!=_aV or(L==1 and SPLITS in(4,6,8,16)),F
  assert NWG in(1,2,4)and(NWG==1 or L==1),F
  assert NS==0 or(WINDOW==0 and L==1 and NS%NWG==0 and 2*NWG<=NS<(CHUNK+63)//64),F
  Z=_mh(L,CHUNK,NWG,MERGE,SPLITS,NS,WG1)
  assert SPLITS<=_ad*_ae,(F,"the grid must fit in one wave")
  assert _ae*(Z+_aY)<=_lw,(F,Z)
  assert _ae*_c*NWG*128<=_fM
  M,D=L*_a,BK
  N,Y,I,Q,ag=(cute.sym_int()for _ in range(5))
  W=(2*HQ+2*HKV)*D
  O=(I,HKV,SPLITS,M,D)
  _gC[F]=cute.compile(_yk,_m(BFloat16,(N,W),(W,1)),_m(Int64,(N,),(1,)),_m(Int64,(N,),(1,)),_m(Int32,(I,),(1,)),_m(Int32,(I,Q),(Q,1)),_m(Float32,(1,),(1,)),_m(Float32,(1,),(1,)),_m(Uint8,(Y,HKV*D),(HKV*D,1)),_m(Uint8,(Y,HKV*D),(HKV*D,1)),_m(Float32,O,(HKV*SPLITS*M*D,SPLITS*M*D,M*D,D,1)),_m(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_m(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_m(Int32,(ag,),(1,),align=4),_m(BFloat16,(I,L,HQ*D),(L*HQ*D,HQ*D,1)),Float32(0.0),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,NWG,NS,NRW,WG1,options="--enable-tvm-ffi")
  _rw(F)
 return _gC[F],F
_qo=math.log2(math.e)
def _At(data,inst,part_o,part_m,part_l,out,ctr=None):
 V,Q=inst
 F=data["config"]
 Z,O,d=_ab
 N=F["batch"]*F["q_len"]
 if ctr is None:
  assert Q[9]not in("trace","tracenc"),"a trace launch writes stamps past its counters: pass its own ctr"
  I=_rw(Q)
  ctr=_nE()[I:I+BK]
 V(data["qkv"].contiguous().view(N,-1),data["positions"],data["cache_loc"],data["cache_seqlens"],data["page_table"],data["k_scale"].view(1),data["v_scale"].view(1),data["k_cache"].view(torch.uint8).view(-1,O*d),data["v_cache"].view(torch.uint8).view(-1,O*d),part_o,part_m,part_l,ctr,out,F["sm_scale"]*F["qk_scale_factor"]*_qo,float(F["rope_theta"]))
 return out
_pf=15
def _B_(L,window,cfg,width):
 assert L==1 and window and 6*384>=window and 8*256>=window,(L,window)
 insts={sc:_A_(L,window,1,*_ab[:2],sc[0],sc[1],_aV,PREFETCH=_s,NWG=2,NS=0,NRW=2,WG1=2)for sc in((8,256),(6,384))}
 def step(data):
  F=(8,256)if data["config"]["batch"]<=_pf else(6,384)
  return _At(data,insts[F],*_fY(data,F[0]))
 def plan(data):
  c=data["config"]
  if((c["num_q_heads"],c["num_kv_heads"],c["head_dim"])==_ab and c["page_size"]==1 and c["q_len"]==L and c["window"]==window and c["rope_theta"]):
   return step(data)
  return _bk(data)
 return plan
_q_=(1,2048,16,86001)
def _B9():
 I,F,N,O=_q_
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _B_(I,F,Q,O)
_cd=_aE("mul")
_hV=_aE("add")
_m1=_aE("sub")
def _xy(vst,h,kb,lane):
 g=lane>>2
 t=lane&3
 V=4*h+(g>>1)
 I=[]
 for Y in(0,1,8,9):
  N=kb+2*t+Y
  I.append(_ey(vst+N*_c+((V^(N&7))<<4)+8*(g&1)))
 a=[[None]*4 for _ in range(4)]
 for q in range(2):
  for F in range(2):
   Z,f1=_bE(_a7(I[2*q][F],I[2*q+1][F],0x5140))
   f2,f3=_bE(_a7(I[2*q][F],I[2*q+1][F],0x7362))
   a[0][2*q+F]=Z
   a[1][2*q+F]=f1
   a[2][2*q+F]=f2
   a[3][2*q+F]=f3
 return a
def _wA(vals):
 while len(vals)>1:
  vals=[_N(vals[2*u],vals[2*u+1])for u in range(len(vals)//2)]
 return vals[0]
@cute.jit
def _yw(ks:Int32,vs:Int32,key_off:Int32,kabs:Int32,qb:cute.Tensor,o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,sl2:Float32,lane:Int32,h:Int32,seq:Int32,c1:Int32,MT:cutlass.Constexpr=2):
 g=lane>>2
 j=lane>>3
 r8=lane&7
 s=[[Float32(0.0)]*4 for _ in range(MT)]
 for F in cutlass.range_constexpr(MT):
  for kq in cutlass.range_constexpr(2):
   aC=key_off+16*F+(j&1)*8+r8
   r=_m8(ks+aC*_c+(((4*h+2*kq+(j>>1))^r8)<<4))
   for cc in cutlass.range_constexpr(2):
    ax,aq=_bE(r[2*cc])
    ay,au=_bE(r[2*cc+1])
    m=2*kq+cc
    s[F]=list(_bh([ax,ay,aq,au],qb[2*m],qb[2*m+1],s[F]))
 va=[_xy(vs,h,key_off+16*F,lane)for F in range(MT)]
 al=Int32(kabs+16*MT>cutlass.min(c1,seq+1))
 hi=cutlass.min(c1-1,seq)
 V=cute.make_rmem_tensor((4*MT,),Float32)
 for F in cutlass.range_constexpr(MT):
  for e in cutlass.range_constexpr(4):
   V[4*F+e]=s[F][e]
 for _ in cutlass.range(_o9(al),unroll=1):
  for F in cutlass.range_constexpr(MT):
   for Y in cutlass.range_constexpr(2):
    ok=Int32(kabs+16*F+8*Y+g<=hi)
    for v0 in cutlass.range_constexpr(2):
     V[4*F+2*Y+v0]=_bj(ok,V[4*F+2*Y+v0])
 nm=[]
 I=[]
 for c in cutlass.range_constexpr(2):
  mx=_wA([V[2*u+c]for u in range(2*MT)])
  for az in(4,8,16):
   mx=_N(mx,_f(mx,Int32(az)))
  O=wm[c]
  N=_N(O,mx*sl2)
  Q=_W(N)
  I.append(_ay(O-Q))
  wm[c]=N
  nm.append(Float32(0.0)-Q)
 pk=[[_bY(V[4*F+2*Y],V[4*F+2*Y+1],sl2,nm[0],nm[1])for Y in range(2)]for F in range(MT)]
 if _aC(_ie(I[0],I[1]))!=0:
  for e in cutlass.range_constexpr(16):
   o[e]=o[e]*I[e&1]
  for c in cutlass.range_constexpr(2):
   wl[c]=wl[c]*I[c]
 d=[[o[4*i+e]for e in range(4)]for i in range(4)]
 dl=[wl[0],wl[1],wl[0],wl[1]]
 for F in cutlass.range_constexpr(MT):
  b0=_bJ(pk[F][0])
  b1=_bJ(pk[F][1])
  for i in cutlass.range_constexpr(4):
   d[i]=_bh(va[F][i],b0,b1,d[i])
  dl=_bh([Int32(_eG)]*4,b0,b1,dl)
 for i in cutlass.range_constexpr(4):
  for e in cutlass.range_constexpr(4):
   o[4*i+e]=d[i][e]
 wl[0]=dl[0]
 wl[1]=dl[1]
@cute.jit
def _u0(o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,xo:Int32):
 for k in cutlass.range_constexpr(16):
  _ax(xo+k*128,o[k])
 for c in cutlass.range_constexpr(2):
  _ax(xo+(16+c)*128,wm[c])
  _ax(xo+(18+c)*128,wl[c])
@cute.jit
def _u1(o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,xo:Int32):
 for c in cutlass.range_constexpr(2):
  V=_aa(xo+(16+c)*128)
  Z=_aa(xo+(18+c)*128)
  F=_N(wm[c],V)
  I=_W(F)
  O=_ay(wm[c]-I)
  Q=_ay(V-I)
  for i in cutlass.range_constexpr(8):
   e=2*i+c
   o[e]=o[e]*O+_aa(xo+e*128)*Q
  wl[c]=wl[c]*O+Z*Q
  wm[c]=F
_c7=BK*_c
_oJ=float("-inf")
_lz=228*1024
_qv=math.log2(math.e)
_nH=(None,"nowait","laskew","laskewc")
def _pq(key,v,lim,limn):
 return _U(Int32(key<lim),v,_U(Int32(key<limn),Int32(_dn),Int32(-1)))
@cute.kernel
def _xB(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,NRW:cutlass.Constexpr,PLANT:cutlass.Constexpr):
 _H()
 NT=(CHUNK+BK-1)//BK
 V=HQ//SPLITS
 W=(2*HQ+2*HKV)*BK
 Q,_,_=cute.arch.thread_idx()
 an,b,_=cute.arch.block_idx()
 I=Q>>5
 F=Q&31
 g=F>>2
 t=F&3
 h=I&1
 aq=I>>1
 aN=mPT.shape[1]
 aH=_g(mQKV)
 ag=cutlass.memory.SmemAllocator()
 Z=ag.allocate_array(Uint8,num_elems=NT*2*_c7,byte_alignment=128).toint()
 Y=ag.allocate_array(Int64,num_elems=NT,byte_alignment=8).toint()
 aU=ag.allocate_array(Int32,num_elems=2*32*8,byte_alignment=16).toint()
 xs=ag.allocate_array(Float32,num_elems=SPLITS*V*_aH,byte_alignment=16).toint()
 ap=ag.allocate_array(Int64,num_elems=1,byte_alignment=8).toint()
 xo=Z+2*_c7+h*_c7+F*4
 n=_ev(_g(mLen)+Int64(b)*4)
 am=Int32(I<2)
 al=Int32(I==NRW)
 a5=am|al
 bB=aH+((Int64(b)*W+(h*_a+g)*BK+4*t)*2)
 a6=_cc(_g(mPos)+Int64(b)*8,a5)
 a4=_cc(_g(mLoc)+Int64(b)*8,al)
 ks=_bo(_g(mKs))
 vs=_bo(_g(mVs))
 aI=an*V
 aZ=aI+cutlass.min(I,Int32(V-1))
 aD=aH+(Int64(b)*W+(HQ+2*HKV)*BK+aZ*BK+8*(F&7))*2
 aE=Int32(I<V)
 if Q==0:
  for i in cutlass.range_constexpr(NT):
   _L(Y+i*8,Int32(_c if i<2 else _c//2))
  _L(ap,Int32(1))
  cute.arch.mbarrier_init_fence()
 _cV()
 cute.arch.barrier()
 aj=n-1
 aS=cutlass.max(aj-(WINDOW-1),Int32(0))
 c0=aS+an*CHUNK
 c1=cutlass.min(n,c0+CHUNK)
 ns=(n-aS+CHUNK-1)//CHUNK
 O=(cutlass.max(c1-c0,Int32(0))+BK-1)//BK
 if Q==0:
  _do(ap,ns*V*_pp)
 ah=_g(mPT)+Int64(b)*Int64(aN)*4
 kq=Q>>3
 aW=Q&63
 aP=aW>>3
 kc=_g(mK)
 vc=_g(mV)
 aR=cutlass.min(aj,c1)
 aF=cutlass.min(n,c1)
 aT=[]
 for tt in cutlass.range_constexpr(2):
  for i in cutlass.range_constexpr(4):
   N=c0+(tt*BK+16*i)+kq
   aT.append(_cH(ah+Int64(N//P)*4,Int32(N<c1),Int32(-1)))
 aG=[]
 for k in cutlass.range_constexpr(1,NT//2):
  for i in cutlass.range_constexpr(8):
   N=c0+((aq+2*k)*BK+8*i)+aP
   aG.append(_cH(ah+Int64(N//P)*4,Int32(N<c1),Int32(-1)))
 for tt in cutlass.range_constexpr(2):
  if tt<O:
   ae=[]
   for i in cutlass.range_constexpr(4):
    N=c0+(tt*BK+16*i)+kq
    ae.append(_pq(N,aT[tt*4+i],aR,aF))
   _kX(Int32(tt),Z,Y,kc,vc,ae,Q)
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 qw=[]
 for m in cutlass.range_constexpr(4):
  a,c=_b7(bB+32*m,am)
  qw+=[a,c]
 nw=_gD(aH+(Int64(b)*W+HQ*BK+F*8)*2,al)
 ba=_b7(aD,aE)
 bd=_b7(aD+8,aE)
 qb=cute.make_rmem_tensor((8,),Int32)
 aw=_bm(cute.math.pow(theta,Float32(2*F)*Float32(1.0/BK)))
 sn,cs=_dq(_cd(_cQ(a6),aw))
 if am!=0:
  y=_xA(qw,sn,cs,t,True)
  for k in cutlass.range_constexpr(8):
   qb[k]=_aQ(y[2*k],y[2*k+1])
  for m in cutlass.range_constexpr(2):
   _b3(aU+(h*32+F)*32+16*m,_aN(qb[4*m]),_aN(qb[4*m+1]),_aN(qb[4*m+2]),_aN(qb[4*m+3]))
 if al&Int32(aj>=c0)&Int32(aj<c1):
  kk=aj-c0
  aV=a4*(HKV*BK)
  _xz(nw,sn,cs,ks,vs,kc+aV,vc+aV,Z+(kk>>6)*(2*_c7)+(kk&63)*_c,kk&7,F,True,_c7)
 bz=scale_log2*ks
 cute.arch.barrier()
 if am==0:
  for m in cutlass.range_constexpr(2):
   x=_c4(aU+(h*32+F)*32+16*m)
   for k in cutlass.range_constexpr(4):
    qb[4*m+k]=x[k]
 o=cute.make_rmem_tensor((16,),Float32)
 wl=cute.make_rmem_tensor((2,),Float32)
 wm=cute.make_rmem_tensor((2,),Float32)
 for k in cutlass.range_constexpr(16):
  o[k]=Float32(0.0)
 for c in cutlass.range_constexpr(2):
  wl[c]=Float32(0.0)
  wm[c]=Float32(_oJ)
 for it in cutlass.range(aq,O,2,unroll=1):
  if const_expr(PLANT=="laskewc"):
   if(it<2)|((Q&32)!=0):
    _h(Y+it*8,Int32(0))
  else:
   _h(Y+it*8,Int32(0))
  for k in cutlass.range_constexpr(1,NT//2):
   nt=aq+2*k
   if(it==nt-2)&(nt<O):
    if const_expr(PLANT in("laskew","laskewc")):
     if(Q&32)!=0:
      _jH(Int32(_fV))
    ae=[]
    for i in cutlass.range_constexpr(8):
     N=c0+(nt*BK+8*i)+aP
     ae.append(_pq(N,aG[(k-1)*8+i],aR,aF))
    _kX(nt,Z,Y,kc,vc,ae,aW)
  aQ=Z+it*(2*_c7)
  _yw(aQ,aQ+_c7,Int32(0),c0+it*BK,qb,o,wl,wm,bz,F,h,aj,c1,4)
 if aq!=0:
  cute.arch.barrier(barrier_id=1,number_of_threads=64)
  _u0(o,wl,wm,xo)
 cute.arch.barrier()
 _e8()
 if O>0:
  if aq==0:
   _u1(o,wl,wm,xo)
   _tJ(o,wl,wm,xs,ap,an,h,F,V)
 if I<V:
  if const_expr(PLANT!="nowait"):
   _fr(ap,Int32(0))
  _s6(xs,mOut,ba,bd,vs,b,aI+I,I,ns,F,1,HQ,SPLITS,V,True)
  if const_expr(PLANT=="nowait"):
   _fr(ap,Int32(0))
def _lA(SPLITS,CHUNK,HQ):
 F=(CHUNK+BK-1)//BK
 return F*2*_c7+F*8+2*32*8*4+HQ*_aH*4+8+512
@cute.jit
def _xC(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,stream,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,NRW:cutlass.Constexpr,PLANT:cutlass.Constexpr):
 _xB(mQKV,mPos,mLoc,mLen,mPT,mKs,mVs,mK,mV,mOut,scale_log2,theta,WINDOW,P,HQ,HKV,SPLITS,CHUNK,NRW,PLANT).launch(use_pdl=True,grid=(SPLITS,mLen.shape[0],1),block=(_c,1,1),smem=_lA(SPLITS,CHUNK,HQ),stream=stream,cluster=[SPLITS,1,1],min_blocks_per_mp=_aq,preferred_smem_carveout=100)
_gc={}
def _Az(WINDOW,P,HQ,HKV,SPLITS,CHUNK,NRW=2,PLANT=None):
 F=(WINDOW,P,HQ,HKV,SPLITS,CHUNK,NRW,PLANT)
 if F not in _gc:
  assert WINDOW>0 and P>=1 and HKV==2 and HQ==_a*HKV and PLANT in _nH,F
  assert SPLITS in(4,8)and HQ%SPLITS==0 and 0<=NRW<4 and CHUNK%BK==0,F
  assert SPLITS*CHUNK>=WINDOW,F
  assert _aq*(_lA(SPLITS,CHUNK,HQ)+1024)<=_lz,F
  D=BK
  I,Q,N,O=(cute.sym_int()for _ in range(4))
  W=(2*HQ+2*HKV)*D
  _gc[F]=cute.compile(_xC,_m(BFloat16,(I,W),(W,1)),_m(Int64,(I,),(1,)),_m(Int64,(I,),(1,)),_m(Int32,(N,),(1,)),_m(Int32,(N,O),(O,1)),_m(Float32,(1,),(1,)),_m(Float32,(1,),(1,)),_m(Uint8,(Q,HKV*D),(HKV*D,1)),_m(Uint8,(Q,HKV*D),(HKV*D,1)),_m(BFloat16,(N,1,HQ*D),(HQ*D,HQ*D,1)),Float32(0.0),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),WINDOW,P,HQ,HKV,SPLITS,CHUNK,NRW,PLANT,options="--enable-tvm-ffi")
 return _gc[F],F
def _zB(data,fn):
 I=data["config"]
 V,N,d=_ab
 F=I["batch"]
 O=torch.empty((F,1,V*d),dtype=torch.bfloat16,device=data["qkv"].device)
 fn(data["qkv"].contiguous().view(F,-1),data["positions"],data["cache_loc"],data["cache_seqlens"],data["page_table"],data["k_scale"].view(1),data["v_scale"].view(1),data["k_cache"].view(torch.uint8).view(-1,N*d),data["v_cache"].view(torch.uint8).view(-1,N*d),O,I["sm_scale"]*I["qk_scale_factor"]*_qv,float(I["rope_theta"]))
 return O
_i0=BK*_c
_oI=float("-inf")
_fr=_di("acquire")
def _xA(w,sn:Float32,cs:Float32,t:Int32,ROPE:cutlass.Constexpr):
 x=[]
 for i in range(8):
  lo,hi=_bc(w[i])
  x+=[lo,hi]
 N=[(x[4*m]*x[4*m]+x[4*m+1]*x[4*m+1])+(x[4*m+2]*x[4*m+2]+x[4*m+3]*x[4*m+3])for m in range(4)]
 I=[N[m]+_f(N[m],Int32(1))for m in range(4)]
 s2=(I[0]+I[2])+(I[1]+I[3])
 ss=s2+_f(s2,Int32(2))
 rr=_bf(_hV(ss*Float32(1.0/BK),Float32(_at)))
 n=[_cd(v,rr)for v in x]
 y=n
 if const_expr(ROPE):
  y=[]
  for m in range(4):
   for e in range(2):
    Q=8*m+2*t+e
    s=_Z(sn,Q)
    V=_Z(cs,Q)
    Y,Z=n[4*m+2*e],n[4*m+2*e+1]
    y+=[_m1(_cd(Y,V),_cd(Z,s)),_hV(_cd(Y,s),_cd(Z,V))]
 return y
@cute.jit
def _xz(w,sn:Float32,cs:Float32,ks:Float32,vs:Float32,krow:Int64,vrow:Int64,slot:Int32,kk:Int32,lane:Int32,ROPE:cutlass.Constexpr,VOFF:cutlass.Constexpr=_i0):
 c=lane&7
 x=[]
 for i in cutlass.range_constexpr(4):
  lo,hi=_bc(w[i])
  x+=[lo,hi]
 Q=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  Q=Q+_f(Q,Int32(4>>m))
 r=_bf(_hV(Q*Float32(1.0/BK),Float32(_at)))
 n=[_cd(v,r)for v in x]
 y=n
 if const_expr(ROPE):
  y=[]
  for j in cutlass.range_constexpr(4):
   s=_Z(sn,c*4+j)
   Z=_Z(cs,c*4+j)
   e,o=n[2*j],n[2*j+1]
   y+=[_m1(_cd(e,Z),_cd(o,s)),_hV(_cd(e,s),_cd(o,Z))]
 V=y
 if lane<16:
  rk=_bm(ks)
  q=[_b_(v,ks,rk)for v in V]
  N,O=_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7])
  _al(krow+Int64(lane*8),N,O)
  _bO(slot+((((lane>>1)^(kk&7))<<4)+(lane&1)*8),N,O)
 else:
  rv=_bm(vs)
  q=[_b_(v,vs,rv)for v in x]
  N,O=_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7])
  Y=lane-16
  _al(vrow+Int64(Y*8),N,O)
  _bO(slot+VOFF+((((Y>>1)^(kk&7))<<4)+(Y&1)*8),N,O)
@cute.jit
def _kX(tile:Int32,ring:Int32,mbar:Int32,kc:Int64,vc:Int64,rows,t:Int32,SST:cutlass.Constexpr=2*_i0,VOFF:cutlass.Constexpr=_i0):
 st=ring+tile*SST
 V=t&7
 O=t>>3
 F=st+O*_c+((V^(O&7))<<4)
 Y=BK//len(rows)
 for i in cutlass.range_constexpr(len(rows)):
  I=rows[i]
  N=_U(Int32(I>=0),Int32(16),Int32(0))
  Q=Int64(cutlass.max(I,Int32(0)))*_c+V*16
  Z=Int32(I!=_dn)
  _bS(F+Y*i*_c,kc+Q,N,Z)
  _bS(F+Y*i*_c+VOFF,vc+Q,N,Z)
 _Y(mbar+tile*8)
_pp=(BK+2)*4
@cute.jit
def _tJ(o:cute.Tensor,wl:cute.Tensor,wm:cute.Tensor,xs:Int32,cmb:Int32,split:Int32,h:Int32,lane:Int32,RPC:cutlass.Constexpr):
 g=lane>>2
 t=lane&3
 for c in cutlass.range_constexpr(2):
  V=h*_a+2*t+c
  O=xs+((split*RPC+V%RPC)*_aH)*4
  F=V//RPC
  Q=_cA(O+16*g,F)
  N=_cA(cmb,F)
  _eO(Q,N,o[c],o[4+c],o[8+c],o[12+c])
  _eO(Q+128,N,o[2+c],o[6+c],o[10+c],o[14+c])
  if g==0:
   _qs(_cA(O+64*4,F),N,wm[c],wl[c])
@cute.jit
def _s6(xs:Int32,mOut:cute.Tensor,g01,g23,vs:Float32,b:Int32,row:Int32,rloc:Int32,ns:Int32,lane:Int32,L:cutlass.Constexpr,HQ:cutlass.Constexpr,SPLITS:cutlass.Constexpr,RPC:cutlass.Constexpr,PERM:cutlass.Constexpr=False):
 q=lane>>3
 dg=lane&7
 N=Float32(_oI)
 O=Float32(0.0)
 ms,ls,os=[],[],[]
 for k in cutlass.range_constexpr(SPLITS//4):
  s=q+4*k
  F=s<ns
  Y=xs+((s*RPC+rloc)*_aH)*4
  ms.append(cutlass.select_(F,_aa(Y+64*4),N))
  ls.append(cutlass.select_(F,_aa(Y+65*4),O))
  w=list(_c4(Y+16*dg))+list(_c4(Y+128+16*dg))
  os.append([cutlass.select_(F,_aN(x),O)for x in w])
 mx=_dh(ms)
 for V in(8,16):
  mx=cute.arch.fmax(mx,_f(mx,Int32(V)))
 Q=[O]*8
 I=O
 for k in cutlass.range_constexpr(SPLITS//4):
  F=ms[k]>N
  wk=_ay(cute.arch.fmax(ms[k]-mx,N))
  I=I+wk*Float32(cutlass.select_(F,ls[k],O))
  for i in cutlass.range_constexpr(8):
   Q[i]=Q[i]+wk*Float32(cutlass.select_(F,os[k][i],O))
 for V in(8,16):
  I=I+_f(I,Int32(V))
  for i in cutlass.range_constexpr(8):
   Q[i]=Q[i]+_f(Q[i],Int32(V))
 ap=vs*_dK(I)
 o=[_a9(Q[i]*ap)for i in range(8)]
 ss=o[0]*o[0]
 for i in cutlass.range_constexpr(1,8):
  ss=cute.math.fma(o[i],o[i],ss)
 for V in(4,2,1):
  ss=ss+_f(ss,Int32(V))
 am=_bf(cute.math.fma(ss,1.0/BK,_at))
 gv=list(_t(g01[0]))+list(_t(g01[1]))+list(_t(g23[0]))+list(_t(g23[1]))
 y=[(o[i]*am)*_bG(gv[i])for i in range(8)]
 if q==0:
  aj=_g(mOut)+((Int64(b)*(L*HQ)+row)*BK+(8 if const_expr(PERM)else 4)*dg)*2
  _al(aj,_v(y[0],y[1]),_v(y[2],y[3]))
  _al(aj+(8 if const_expr(PERM)else 64),_v(y[4],y[5]),_v(y[6],y[7]))
def _Ch(L,window,cfg,width):
 F,I=8,256
 assert L==1 and window and F*I>=window,(L,window)
 fn,_=_Az(window,1,*_ab[:2],F,I)
 def step(data):
  return _zB(data,fn)
 def plan(data):
  c=data["config"]
  if((c["num_q_heads"],c["num_kv_heads"],c["head_dim"])==_ab and c["page_size"]==1 and c["q_len"]==L and c["window"]==window and c["rope_theta"]):
   return step(data)
  return _bk(data)
 return plan
_rb=(1,2048,32,86001)
def _Cg():
 I,F,N,O=_rb
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _Ch(I,F,Q,O)
_fF=_aE("mul")
_ol=_aE("add")
_tl=_aE("sub")
@cute.jit
def _tR(sga:Int32,g01,g23):
 I=list(_t(g01[0]))+list(_t(g01[1]))+list(_t(g23[0]))+list(_t(g23[1]))
 F=[_bG(v)for v in I]
 _b3(sga,F[0],F[1],F[2],F[3])
 _b3(sga+16,F[4],F[5],F[6],F[7])
_pM=float("-inf")
@dsl_user_op
def _in(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*2),[_i(addr,Int64)],"ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];","=r,=r,l",side_effects=True)
 return _au(F,Int32,2)
@dsl_user_op
def _AP(dep:Int32,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i64()]*2),[_i(dep,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0x7fffffff;\n\tmov.u64 $0, 0;\n\tmov.u64 $1, 0;\n\t""@p mov.u64 $0, %globaltimer;\n\t@p mov.u64 $1, %clock64;\n\t}","=l,=l,r",side_effects=True)
 return _au(F,Int64,2)
_f1=_di("acquire")
_qO=(BK+2)*4
@cute.jit
def _tS(xs:Int32,mOut:cute.Tensor,sga:Int32,vs:Float32,b:Int32,row:Int32,rloc:Int32,ns:Int32,lane:Int32,cmb:Int32,WAIT:cutlass.Constexpr,L:cutlass.Constexpr,HQ:cutlass.Constexpr,SPLITS:cutlass.Constexpr,RPC:cutlass.Constexpr,PERM:cutlass.Constexpr=False):
 q=lane>>3
 dg=lane&7
 Q=Float32(_pM)
 N=Float32(0.0)
 sg=list(_bz(sga))+list(_bz(sga+16))
 if const_expr(WAIT):
  _f1(cmb,Int32(0))
 ms,ls,os=[],[],[]
 for k in cutlass.range_constexpr(SPLITS//4):
  s=q+4*k
  I=s<ns
  Z=xs+((s*RPC+rloc)*_aH)*4
  an=xs+(s*RPC*_aH+64+2*rloc)*4
  ms.append(cutlass.select_(I,_aa(an),Q))
  ls.append(cutlass.select_(I,_aa(an+4),N))
  os.append([cutlass.select_(I,_aN(x),N)for x in _c4(Z+16*dg)])
 mx=_dh(ms)
 for V in(8,16):
  mx=cute.arch.fmax(mx,_f(mx,Int32(V)))
 F=[N]*8
 O=N
 ap,ae=[],[]
 for k in cutlass.range_constexpr(SPLITS//4):
  I=ms[k]>Q
  wk=_ay(cute.arch.fmax(ms[k]-mx,Q))
  ap.append(wk)
  ae.append(I)
  O=O+wk*Float32(cutlass.select_(I,ls[k],N))
  for i in cutlass.range_constexpr(4):
   F[i]=F[i]+wk*Float32(cutlass.select_(I,os[k][i],N))
 for V in(8,16):
  O=O+_f(O,Int32(V))
  for i in cutlass.range_constexpr(4):
   F[i]=F[i]+_f(F[i],Int32(V))
 ay=vs*_dK(O)
 if const_expr(WAIT):
  _f1(cmb+8,Int32(0))
 for k in cutlass.range_constexpr(SPLITS//4):
  s=q+4*k
  Z=xs+((s*RPC+rloc)*_aH)*4
  w=_c4(Z+128+16*dg)
  for i in cutlass.range_constexpr(4):
   F[4+i]=F[4+i]+ap[k]*Float32(cutlass.select_(ae[k],_aN(w[i]),N))
 for V in(8,16):
  for i in cutlass.range_constexpr(4,8):
   F[i]=F[i]+_f(F[i],Int32(V))
 o=[_a9(F[i]*ay)for i in range(8)]
 sq=[cute.math.fma(o[2*i+1],o[2*i+1],o[2*i]*o[2*i])for i in range(4)]
 ss=(sq[0]+sq[1])+(sq[2]+sq[3])
 for V in(4,2,1):
  ss=ss+_f(ss,Int32(V))
 aw=_rz(cute.math.fma(ss,1.0/BK,_at))
 y=[(o[i]*aw)*sg[i]for i in range(8)]
 if q==0:
  am=_g(mOut)+((Int64(b)*(L*HQ)+row)*BK+(8 if const_expr(PERM)else 4)*dg)*2
  _al(am,_v(y[0],y[1]),_v(y[2],y[3]))
  _al(am+(8 if const_expr(PERM)else 64),_v(y[4],y[5]),_v(y[6],y[7]))
_fx={}
_hs=None
def _oV():
 global _hs
 if _hs is None:
  _hs=torch.zeros(_o,dtype=torch.int32,device="cuda")
  torch.cuda.synchronize()
 return _hs
def _sz(key):
 if key not in _fx:
  _fx[key]=len(_fx)*BK
  assert _fx[key]+BK<=_o
 return _fx[key]
_rN=math.log2(math.e)
def _BC(data,inst,part_o,part_m,part_l,out,ctr=None):
 V,Q=inst
 F=data["config"]
 Z,O,d=_ab
 N=F["batch"]*F["q_len"]
 if ctr is None:
  assert Q[9]not in("trace","tracenc"),"a trace launch writes stamps past its counters: pass its own ctr"
  I=_sz(Q)
  ctr=_oV()[I:I+BK]
 V(data["qkv"].contiguous().view(N,-1),data["positions"],data["cache_loc"],data["cache_seqlens"],data["page_table"],data["k_scale"].view(1),data["v_scale"].view(1),data["k_cache"].view(torch.uint8).view(-1,O*d),data["v_cache"].view(torch.uint8).view(-1,O*d),part_o,part_m,part_l,ctr,out,F["sm_scale"]*F["qk_scale_factor"]*_rN,float(F["rope_theta"]))
 return out
_cg=_a*_a
_pN=1.0/256
_kw=float("-inf")
_nm="wg"
_ht=_a*32*8
_v1s_ow_Cfg=collections.namedtuple("_v1s_ow_Cfg","NS LA RB")
_dY=_v1s_ow_Cfg(NS=8,LA=7,RB=16)
assert _dY.LA<_dY.NS and _dY.RB>=2*_dY.LA and _dY.RB&(_dY.RB-1)==0
@dsl_user_op
def _z5(addr:Int32,a:Float32,b:Float32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int32),_i(a,Float32),_i(b,Float32)],"st.shared.v2.f32 [$0], {$1, $2};","r,f,f",side_effects=True)
@dsl_user_op
def _pO(addr:Int64,v:Int64,*,loc=None,ip=None):
 _r(None,[_i(addr,Int64),_i(v,Int64)],"st.global.u64 [$0], $1;","l,l",side_effects=True)
@dsl_user_op
def _eX(dst:Int32,src:Int64,size:Int32,go:Int32,*,loc=None,ip=None):
 _r(None,[_i(dst,Int32),_i(src,Int64),_i(size,Int32),_i(go,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p cp.async.cg.shared.global [$0], [$1], 16, $2;\n\t}","r,l,r,r",side_effects=True)
@dsl_user_op
def _cY(p:Int32,a:Float32,b:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(T.f32(),[_i(p,Int32),_i(a,Float32),_i(b,Float32)],"{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, $3, q;\n\t}","=f,r,f,f"))
@dsl_user_op
def _xV(x:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(x,Float32)],"mov.b32 $0, $1;","=r,f"))
@cute.jit
def _l8(ctr:Int64,cta:Int32,k:cutlass.Constexpr,dep:Int32):
 N,I=_AP(dep)
 F=ctr+Int64(BK*4)+Int64(cta)*(16*8)
 _pO(F+8*k,N)
 _pO(F+8*(8+k),I)
@cute.jit
def _u_(mK:cute.Tensor,mV:cute.Tensor,pt_row:Int64,kbase:Int32,vbase:Int32,full:Int32,tid:Int32,h:Int32,c0:Int32,seq:Int32,c1:Int32,ntiles:Int32,HKV:cutlass.Constexpr):
 Q=BK*4//128
 F=BK//Q
 N=tid>>2
 ch=4*h+(tid&3)
 O=[]
 for i in cutlass.range_constexpr(2):
  for u in cutlass.range_constexpr(Q):
   I=c0+i*BK+N+F*u
   O.append(_cH(pt_row+Int64(I)*4,Int32(I<c1),Int32(0)))
 kc=mK.iterator.toint()
 vc=mV.iterator.toint()
 ak=cutlass.min(seq,c1)
 for i in cutlass.range_constexpr(2):
  if i<ntiles:
   Y=i*(BK*_c)+N*_c+((ch^(N&7))<<4)
   for u in cutlass.range_constexpr(Q):
    I=c0+i*BK+N+F*u
    V=Int32(I<ak)
    go=V|Int32(I>=c1)
    Z=Int64(O[i*Q+u]*V)*(HKV*BK)+ch*16
    _eX(kbase+Y+u*F*_c,kc+Z,V*16,go)
    _eX(vbase+Y+u*F*_c,vc+Z,V*16,go)
   _Y(full+i*8)
@cute.jit
def _v4(n:Int32)->Int32:
 return(n>>1)&3
@cute.jit
def _gJ(vst:Int32,vt:Int32,h:Int32,warp:Int32,lane:Int32):
 m=lane>>3
 n=16*warp+(lane&7)+8*(m&1)
 O=_v4(n)
 N=vst+lane*_c+(((h*4+warp)^(lane&7))<<4)
 r=[_t2(N+F*32*_c)for F in range(BK//32)]
 for F in cutlass.range_constexpr(BK//32):
  a=_a7(r[F][0],r[F][1],0x6420)
  b=_a7(r[F][0],r[F][1],0x7531)
  c=_a7(r[F][2],r[F][3],0x6420)
  d=_a7(r[F][2],r[F][3],0x7531)
  _vD(vt+n*BK+(((2*F+(m>>1))^O)<<4),a,b,c,d)
@cute.jit
def _kz(acc:cute.Tensor,mrun:cute.Tensor,alpha:cute.Tensor,c:Float32,ROWS:cutlass.Constexpr=2):
 for Y in cutlass.range_constexpr(ROWS):
  F=[acc[2*Y+V+4*k]for V in range(2)for k in range(2)]
  for Z in cutlass.range_constexpr(2,BK//8):
   for V in cutlass.range_constexpr(2):
    q=V*2+(Z&1)
    F[q]=_N(F[q],acc[2*Y+V+4*Z])
  I=_N(_N(F[0],F[1]),_N(F[2],F[3]))
  I=_N(I,_f(I,Int32(1)))
  I=_N(I,_f(I,Int32(2)))
  O=mrun[Y]
  N=_N(O,I*c)
  Q=_W(N)
  alpha[Y]=_ay(O-Q)
  mrun[Y]=N
  ae=Float32(8.0)-Q
  for Z in cutlass.range_constexpr(BK//8):
   for V in cutlass.range_constexpr(2):
    i=2*Y+V+4*Z
    acc[i]=_mE(acc[i],c,ae)
@cute.jit
def _nP(w,sc:Int32,ROPE:cutlass.Constexpr):
 x=[]
 for i in cutlass.range_constexpr(4):
  lo,hi=_bc(w[i])
  x+=[lo,hi]
 I=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  I=I+_f(I,Int32(4>>m))
 rr=_bf(_ol(I*Float32(1.0/BK),Float32(_at)))
 y=[_fF(v,rr)for v in x]
 if const_expr(ROPE):
  s0,k0,s1,k1=_bz(sc)
  s2,k2,s3,k3=_bz(sc+16)
  Y=[s0,s1,s2,s3]
  O=[k0,k1,k2,k3]
  e=y
  y=[]
  for k in cutlass.range_constexpr(4):
   Q,V=e[2*k],e[2*k+1]
   y+=[_tl(_fF(Q,O[k]),_fF(V,Y[k])),_ol(_fF(Q,Y[k]),_fF(V,O[k]))]
 return x,y
@cute.jit
def _ky(kbase:Int32,vbase:Int32,s:Int32,kt:Int32,seq:Int32,c1:Int32,jn:Int32,kind:Int32,c8:Int32,h:Int32,nw0:Int32,nw1:Int32,bar:Int32):
 if Int32(kt+BK>seq)&Int32(kt<c1):
  p=seq+jn
  if Int32(p>=kt)&Int32(p<kt+BK)&Int32(p<c1):
   I=p-kt
   F=_U(kind,vbase,kbase)+s*(BK*_c)+I*_c
   _dv(F+(((4*h+(c8>>1))^(I&7))<<4)+(c8&1)*8,nw0,nw1)
  _j()
  _M(bar,Int32(128))
_hu={}
def _Cw(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE=None,PREFETCH=1,PLANT=None,HPC=1):
 MERGE=MERGE or _bl
 return _z6(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,HPC)
_l7="t1th"
_bC=2*BK
_h1=_cg//_b
_gu=_h1//_k
_nO=(None,"nowait","relaxed","trace","nobar5","nobar6","nobar7","nobar7late","late7","tracebar")
@cute.jit
def _yS(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,theta:Float32,ks:Float32,vs:Float32,q_ptr,scb:Int32,h:Int32,qh:Int32,q:Int32,b:Int32,WINDOW:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr):
 N=WINDOW>0
 W=(2*HQ+2*HKV)*BK
 ah=_g(mQKV)
 F=b*_a
 ag=Int32(_e)
 Z=q&7
 j=q>>3
 aj=4*qh+(j>>3)
 rq=16*(j>>3)+(j&7)
 qw=_dV(ah+((Int64(F+aj)*W+(h*_a+(j&7))*BK+8*Z)*2))
 tw=q&127
 jn=tw>>4
 Q=(tw>>3)&1
 c8=tw&7
 ax=_dV(ah+((Int64(F+jn)*W+(HQ+Q*HKV+h)*BK+8*c8)*2))
 aq=_cr(_g(mLoc)+Int64(F+jn)*8)
 Y=scb+h*_ht
 if const_expr(N):
  ay=_cr(_g(mPos)+Int64(F+(q>>5))*8)
  O=_bm(cute.math.pow(theta,Float32(2*(q&31))*Float32(1.0/BK)))
  sa,ca=_dq(_fF(_cQ(ay),O))
  _z5(Y+q*8,sa,ca)
  _M(ag,Int32(256))
 ae=q_ptr.toint()+h*(_cg*BK)
 _,y=_nP(qw,Y+(aj*32+4*Z)*8,N)
 am=(_O(y[0],y[1],y[2],y[3]),_O(y[4],y[5],y[6],y[7]))
 for v1,(lo,hi)in enumerate((am,(Int32(0),Int32(0)))):
  r=rq+8*v1
  _dv(ae+r*BK+(((Z>>1)^((r>>1)&3))<<4)+(Z&1)*8,lo,hi)
 xn,yn=_nP(ax,Y+(jn*32+4*c8)*8,N)
 V=_cY(Q,vs,ks)
 rs=_bm(V)
 I=[_b_(_cY(Q,xn[i],yn[i]),V,rs)for i in range(8)]
 au=_O(I[0],I[1],I[2],I[3])
 aw=_O(I[4],I[5],I[6],I[7])
 _j()
 _M(ag,Int32(256))
 return au,aw,aq
@cute.jit
def _up(acc_O:cute.Tensor,mrun:cute.Tensor,xs:Int32,cmb:Int32,split:Int32,w:Int32,g:Int32,t:Int32):
 I=_gu
 N=Float32(_pN)
 j=8*w+g
 F=j//I
 ap=xs+((split*I+j%I)*_aH)*4
 V=_cA(cmb,F)
 ag=_cA(cmb+8,F)
 e=g&1
 O=[[acc_O[8*Q]*N,acc_O[8*Q+4]*N,acc_O[8*Q+1]*N,acc_O[8*Q+5]*N]for Q in range(4)]
 aj=[[_f(_cY(e,O[2*k][i],O[2*k+1][i]),Int32(4))for i in range(4)]for k in range(2)]
 ah=_cA(xs+(split*I*_aH)*4+64*e+16*t,F)
 ae=_f(mrun[0],Int32(4))
 Z=_f(acc_O[32]*N,Int32(4))
 if Int32(t==0)&Int32(e==0):
  _eO(_cA(xs+(split*I*_aH+64)*4,F),V,mrun[0],acc_O[32]*N,ae,Z)
 for k in cutlass.range_constexpr(2):
  for r in cutlass.range_constexpr(2):
   v=[_cY(e^r,aj[k][i],O[2*k+r][i])for i in range(4)]
   _eO(ah+r*(_aH*4)+128*k,V if k==0 else ag,v[0],v[1],v[2],v[3])
@cute.jit
def _yR(acc:cute.Tensor,kt:Int32,t:Int32,j:Int32,seq:Int32,c1:Int32,WINDOW:cutlass.Constexpr):
 O=cutlass.min(c1-1,seq+j)
 Q=seq+j-(WINDOW-1)
 for c in cutlass.range_constexpr(BK//8):
  for I in cutlass.range_constexpr(2):
   F=kt+2*t+I+8*c
   acc[I+4*c]=_bj(Int32(F<=O)&Int32(F>=Q),acc[I+4*c])
_kx=[i for i in range(36)if(i>>1)&1==0]
@cute.jit
def _lM(acc_O:cute.Tensor,mrun:cute.Tensor,at:Int32):
 v=[acc_O[i]for i in _kx]+[mrun[0],Float32(0.0)]
 for e in cutlass.range_constexpr(_bR):
  _b3(at+e*(128*16),v[4*e],v[4*e+1],v[4*e+2],v[4*e+3])
@cute.jit
def _nn(acc_O:cute.Tensor,mrun:cute.Tensor,at:Int32,at2:Int32,THREE:cutlass.Constexpr):
 I=[at,at2]if const_expr(THREE)else[at]
 O=[[x for e in range(_bR)for x in _bz(a+e*(128*16))]for a in I]
 m=mrun[0]
 for o in O:
  m=_N(m,o[18])
 Q=_W(m)
 N=[_ay(mrun[0]-Q)]+[_ay(o[18]-Q)for o in O]
 mrun[0]=m
 for k,i in enumerate(_kx):
  F=acc_O[i]*N[0]
  for q in cutlass.range_constexpr(len(I)):
   F=F+O[q][k]*N[q+1]
  acc_O[i]=F
@cute.jit
def _z7(tiled_mma_qk8:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK8:cute.Tensor,sVt:cute.Tensor,sQ:cute.Tensor,vbase:Int32,vtbase:Int32,xch2:Int32,h:Int32,qh:Int32,tw:Int32,seq:Int32,rk0:Int32,c1:Int32,sl2:Float32):
 w=tw>>5
 Q=tw&31
 g=Q>>2
 t=Q&3
 N=tiled_mma_qk8.get_slice(tw)
 I=tiled_mma_pv.get_slice(tw)
 am=N.make_fragment_B(N.partition_B(sK8))
 an=N.make_fragment_A(N.partition_A(sQ))
 aj=I.make_fragment_B(I.partition_B(sVt))
 ah=I.make_fragment_A(I.partition_shape_A((_cg,BK)))
 F=cute.make_rmem_tensor(N.partition_shape_C((_cg,_a)),Float32)
 O=cute.make_rmem_tensor(I.partition_shape_C((_cg,_I)),Float32)
 V=cute.make_rmem_tensor((2,),Float32)
 _cF(tiled_mma_qk8,F,an,am,h,Int32(0))
 _gJ(vbase+2*(BK*_c),vtbase+_I*BK,h,w,Q)
 _j()
 warpgroup.wait_group(0)
 hi=cutlass.min(c1-1,seq+4*qh+w)
 for v0 in cutlass.range_constexpr(2):
  F[v0]=_bj(Int32(rk0+2*t+v0<=hi),F[v0])
 Y=_N(F[0],F[1])
 Y=_N(Y,_f(Y,Int32(1)))
 Y=_N(Y,_f(Y,Int32(2)))
 Z=Y*sl2
 V[0]=Z
 V[1]=Float32(_kw)
 al=Float32(8.0)-_W(Z)
 for v0 in cutlass.range_constexpr(2):
  F[v0]=_mE(F[v0],sl2,al)
 ak=cute.recast_tensor(ah,Int32)
 ak[0]=_O(F[0],F[1],Float32(0.0),Float32(0.0))
 for i in cutlass.range_constexpr(1,4):
  ak[i]=Int32(0)
 for i in cutlass.range_constexpr(cute.size(O)):
  O[i]=Float32(0.0)
 _M(Int32(1),Int32(128))
 warpgroup.fence()
 ag=cute.make_mma_atom(tiled_mma_pv.op)
 ag.set(warpgroup.Field.ACCUMULATE,True)
 cute.gemm(ag,O,ah[None,None,0],aj[None,None,0,1],O)
 warpgroup.commit_group()
 warpgroup.wait_group(0)
 _lM(O,V,xch2+tw*16)
@cute.jit
def _u9(mK:cute.Tensor,mV:cute.Tensor,sl2:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK:cute.Tensor,sVt:cute.Tensor,sQ:cute.Tensor,kbase:Int32,vbase:Int32,vtbase:Int32,full:Int32,xch:Int32,xch2:Int32,xs:Int32,cmb:Int32,h:Int32,qh:Int32,k:Int32,tw:Int32,split:Int32,seq:Int32,c0:Int32,c1:Int32,ntiles:Int32,has_rem:Int32,nw0:Int32,nw1:Int32,loc:Int64,ctr:Int64,row:Int32,trc:Int32,WINDOW:cutlass.Constexpr,HKV:cutlass.Constexpr,PLANT:cutlass.Constexpr):
 ae=PLANT=="trace"
 aA=PLANT=="tracebar"
 aE=Int32(h==0)&Int32(qh==0)&Int32(tw==0)
 w=tw>>5
 Y=tw&31
 g=Y>>2
 t=Y&3
 am=Int32(2)+k
 jn=tw>>4
 V=(tw>>3)&1
 c8=tw&7
 p=seq+jn
 if Int32(k==0)&Int32(qh==0)&Int32(p>=c0)&Int32(p<c1):
  ak=_g(mK)+Int64(V)*(_g(mV)-_g(mK))
  _al(ak+loc*(HKV*BK)+Int64(h*BK+8*c8),nw0,nw1)
 if Int32(k==0)&has_rem:
  an=c0+_bC
  if Int32(p>=an)&Int32(p<c1):
   kk=p-an
   ap=_U(V,vbase,kbase)+2*(BK*_c)+kk*_c
   _dv(ap+(((4*h+(c8>>1))^(kk&7))<<4)+(c8&1)*8,nw0,nw1)
  _j()
  if const_expr(PLANT!="nobar6"):
   cute.arch.barrier_arrive(barrier_id=_co,number_of_threads=256)
 N=tiled_mma_qk.get_slice(tw)
 I=tiled_mma_pv.get_slice(tw)
 au=N.make_fragment_B(N.partition_B(sK))
 aw=N.make_fragment_A(N.partition_A(sQ))
 al=I.make_fragment_B(I.partition_B(sVt))
 Z=I.make_fragment_A(I.partition_shape_A((_cg,BK)))
 Q=cute.make_rmem_tensor(N.partition_shape_C((_cg,BK)),Float32)
 F=cute.make_rmem_tensor(I.partition_shape_C((_cg,_I)),Float32)
 O=cute.make_rmem_tensor((2,),Float32)
 ag=cute.make_rmem_tensor((2,),Float32)
 for i in cutlass.range_constexpr(cute.size(F)):
  F[i]=Float32(0.0)
 for v1 in cutlass.range_constexpr(2):
  O[v1]=Float32(_kw)
 if ntiles>k:
  kt=c0+k*BK
  _h(full+k*8,Int32(0))
  _ky(kbase,vbase,k,kt,seq,c1,jn,V,c8,h,nw0,nw1,am)
  _cF(tiled_mma_qk,Q,aw,au,h,k)
  _gJ(vbase+k*(BK*_c),vtbase+k*(_b*_I*BK),h,w,Y)
  _j()
  warpgroup.wait_group(0)
  if _cn(kt,seq,c1,WINDOW)!=0:
   _yR(Q,kt,t,4*qh+w,seq,c1,WINDOW)
  _kz(Q,O,ag,sl2,1)
  _M(am,Int32(128))
  _bn(Q,Z)
  _cS(tiled_mma_pv,F,Z,al,_b*k)
  warpgroup.wait_group(0)
 if ntiles>0:
  at=xch+tw*16
  if k==1:
   _lM(F,O,at)
   if const_expr(PLANT!="nobar5"):
    cute.arch.barrier_arrive(barrier_id=_bR,number_of_threads=256)
  else:
   if const_expr(PLANT!="nobar5"):
    cute.arch.barrier(barrier_id=_bR,number_of_threads=256)
   if has_rem!=0:
    if const_expr(PLANT not in("nobar7","nobar7late")):
     cute.arch.barrier(barrier_id=_aP,number_of_threads=256)
    _nn(F,O,at,xch2+tw*16,True)
   else:
    _nn(F,O,at,at,False)
   _e8()
   _up(F,O,xs,cmb,split,w,g,t)
   if const_expr(ae):
    if trc!=0:
     _l8(ctr,row,5,_xV(F[0]))
@cute.kernel
def _wJ(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mCtr:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,tiled_mma_qk8:cute.TiledMma,sK_layout:cute.ComposedLayout,sK8_layout:cute.ComposedLayout,sVt_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,PREFETCH:cutlass.Constexpr,PLANT:cutlass.Constexpr):
 _H()
 aq=PLANT=="trace"
 V=_gu
 F,_,_=cute.arch.thread_idx()
 N,b,z=cute.arch.block_idx()
 h=z&1
 qh=z>>1
 O,_,_=cute.arch.grid_dim()
 wg=cute.arch.make_warp_uniform(F//128)
 ak=F>>5
 aQ=Int32(z==0)&Int32(F==128)
 ba=Int32(F==0)&Int32(z==0)
 aF=N
 aA=_g(mCtr)
 I=cutlass.memory.SmemAllocator()
 Y=I.allocate_array(Uint8,num_elems=_aq*BK*_c,byte_alignment=1024)
 Z=I.allocate_array(Uint8,num_elems=_aq*BK*_c,byte_alignment=1024)
 am=I.allocate_array(Uint8,num_elems=2*_b*_I*BK,byte_alignment=1024)
 aj=I.allocate_array(Uint8,num_elems=2*_cg*BK,byte_alignment=1024)
 aX=I.allocate_array(Int32,num_elems=_dY.RB*BK,byte_alignment=16).toint()
 ap=I.allocate_array(Int64,num_elems=_aq,byte_alignment=8).toint()
 a9=I.allocate_array(Uint8,num_elems=2*_ht,byte_alignment=16).toint()
 bh=I.allocate_array(Float32,num_elems=_bR*128*4,byte_alignment=16).toint()
 aG=I.allocate_array(Float32,num_elems=_bR*128*4,byte_alignment=16).toint()
 xs=I.allocate_array(Float32,num_elems=_k*V*_aH,byte_alignment=16).toint()
 ag=I.allocate_array(Int64,num_elems=2,byte_alignment=8).toint()
 aP=I.allocate_array(Float32,num_elems=V*32*8,byte_alignment=16).toint()+(F&63)*32
 ae=am.toint()
 n=_ev(_g(mLen)+Int64(b)*4)
 ks=_bo(_g(mKs))
 vs=_bo(_g(mVs))
 r=_h1*qh+N*V+cutlass.min(ak,Int32(V-1))
 W=(2*HQ+2*HKV)*BK
 Q=mPT.shape[1]
 aD=_g(mPT)+Int64(b)*Int64(Q)*4
 if const_expr(PREFETCH):
  if F==0:
   ay=((Q*4+O-1)//O+15)//16*16
   au=cutlass.min(N*ay,Q*4)
   aU=cutlass.min(au+ay,Q*4)
   a0=(Int64(b)*Int64(Q)*4+Int64(au))//16*16
   a1=(Int64(b)*Int64(Q)*4+Int64(aU))//16*16
   if a1>a0:
    _mm(_g(mPT)+a0,Int32(a1-a0))
 if F==0:
  for s in cutlass.range_constexpr(_aq):
   _L(ap+s*8,Int32(128))
  _L(ag,Int32(1))
  _L(ag+8,Int32(1))
  _bI()
 _cV()
 if F<128:
  aw=8*BK//16
  for kk in cutlass.range_constexpr(-(-2*_b*aw//128)):
   i=kk*128+F
   if i<2*_b*aw:
    _dP(ae+(i//aw)*(_I*BK)+64*BK+(i%aw)*16,Int32(_e5))
  _j()
 cute.arch.sync_threads()
 aL=Int32(0)
 aM=Int32(0)
 aK=Int64(0)
 if wg!=0:
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  aL,aM,aK=_yS(mQKV,mPos,mLoc,theta,ks,vs,aj,a9,h,qh,F-128,b,WINDOW,HQ,HKV)
  if const_expr(aq):
   if aQ!=0:
    _l8(aA,aF,2,_n(aj.toint()+h*(_cg*BK)))
 ax=n-_a
 aJ=cutlass.max(ax-(WINDOW-1),Int32(0))
 c0=aJ+N*_bC
 c1=_U(Int32(N==O-1),n,cutlass.min(n,c0+_bC))
 al=(cutlass.max(c1-c0,Int32(0))+BK-1)//BK
 ns=cutlass.min((n-aJ+_bC-1)//_bC,O)
 if F==0:
  _do(ag,ns*V*(_qO-32*4))
  _do(ag+8,ns*V*(32*4))
 ah=Int32(N==O-1)&Int32(c1>c0+_bC)
 aO=cute.make_tensor(cute.recast_ptr(am,sVt_layout.inner,dtype=_u),sVt_layout.outer)
 sQ=cute.make_tensor(cute.recast_ptr(aj,sQ_layout.inner,dtype=_u),sQ_layout.outer)
 if wg==0:
  if c0<n:
   _u_(mK,mV,aD,Y.toint(),Z.toint(),ap,F,h,c0,ax,c1,cutlass.min(al,Int32(2)),HKV)
  if ah!=0:
   aN=c0+_bC
   kk=F>>2
   if kk>=c1-aN:
    _dP(Z.toint()+2*(BK*_c)+kk*_c+(((4*h+(F&3))^(kk&7))<<4),Int32(0))
   if const_expr(PLANT!="nobar6"):
    cute.arch.barrier(barrier_id=_co,number_of_threads=256)
   a7=cute.make_tensor(cute.recast_ptr(Y+2*(BK*_c),sK8_layout.inner,dtype=_u),sK8_layout.outer)
   _z7(tiled_mma_qk8,tiled_mma_pv,a7,aO,sQ,Z.toint(),ae,aG,h,qh,F,ax,aN,c1,scale_log2*ks)
   if const_expr(PLANT not in("nobar7","nobar7late")):
    cute.arch.barrier_arrive(barrier_id=_aP,number_of_threads=256)
 else:
  sK=cute.make_tensor(cute.recast_ptr(Y,sK_layout.inner,dtype=_u),sK_layout.outer)
  _u9(mK,mV,scale_log2*ks,tiled_mma_qk,tiled_mma_pv,sK,aO,sQ,Y.toint(),Z.toint(),ae,ap,bh,aG,xs,ag,h,qh,wg-1,F-128*wg,N,ax,c0,c1,al,ah,aL,aM,aK,aA,aF,aQ,WINDOW,HKV,PLANT)
 cute.arch.griddepcontrol_wait()
 aB=_g(mQKV)+(Int64(b*_a+(r>>3))*W+(HQ+2*HKV+h*_a+(r&7))*BK+4*(F&7))*2
 aZ,a4=_in(aB),_in(aB+64)
 if ak<V:
  _tR(aP,aZ,a4)
  r=_h1*qh+N*V+ak
  aW=(r>>3)*HQ+h*_a+(r&7)
  _tS(xs,mOut,aP,vs,b,aW,ak,ns,F&31,ag,PLANT!="nowait",_a,HQ,_k,V)
  if const_expr(aq):
   if ba!=0:
    _l8(aA,aF,7,_n(aX))
def _hJ():
 return(2*_aq*BK*_c+2*_b*_I*BK+2*_cg*BK+_dY.RB*BK*4+_aq*8+2*_ht+2*_bR*128*16+_k*_gu*_aH*4+8+1024+128+_gu*32*8*4+16+8)
@cute.jit
def _wK(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mCtr:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,stream,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,PREFETCH:cutlass.Constexpr,PLANT:cutlass.Constexpr):
 K=cute.nvgpu.OperandMajorMode.K
 ae=warpgroup.OperandSource.RMEM
 O=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_cg,BK))
 N=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_cg,_I),a_source=ae)
 F=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_cg,_a))
 I=warpgroup.SmemLayoutAtomKind
 Y=cute.tile_to_shape(warpgroup.make_smem_layout_atom(I.K_SW128,_u),(BK,_c,_aq),(0,1,2))
 Q=cute.tile_to_shape(warpgroup.make_smem_layout_atom(I.K_SW128,_u),(_a,_c,1),(0,1,2))
 V=cute.tile_to_shape(warpgroup.make_smem_layout_atom(I.K_SW64,_u),(_I,BK,2*_b),(0,1,2))
 Z=cute.tile_to_shape(warpgroup.make_smem_layout_atom(I.K_SW64,_u),(_cg,BK,2),(0,1,2))
 _wJ(mQKV,mPos,mLoc,mLen,mPT,mKs,mVs,mK,mV,mCtr,mOut,scale_log2,theta,O,N,F,Y,Q,V,Z,WINDOW,P,HQ,HKV,PREFETCH,PLANT).launch(use_pdl=True,grid=(_k,mLen.shape[0],HKV*_b),block=(_a0,1,1),smem=_hJ(),stream=stream,cluster=[_k,1,1],min_blocks_per_mp=2,preferred_smem_carveout=100)
def _z6(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,HPC):
 F=(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,_nm,HPC)
 if F not in _hu:
  ah=WINDOW+L-1
  O=ah-(_k-1)*_bC
  assert L==_a and HQ==_k and HKV==2 and WINDOW==2048 and P==1 and HPC==1,F
  assert MERGE==_l7 and PREFETCH in(0,1)and PLANT in _nO,F
  assert SPLITS==_k and _bC<O<=_bC+_a and CHUNK>=O,(F,O)
  assert _hJ()+2048<=228*1024,(F,_hJ())
  M,D=L*_a,BK
  N,Z,I,V,ag=(cute.sym_int()for _ in range(5))
  W=(2*HQ+2*HKV)*D
  Q=(I,HKV,SPLITS,M,D)
  _hu[F]=cute.compile(_wK,_m(BFloat16,(N,W),(W,1)),_m(Int64,(N,),(1,)),_m(Int64,(N,),(1,)),_m(Int32,(I,),(1,)),_m(Int32,(I,V),(V,1)),_m(Float32,(1,),(1,)),_m(Float32,(1,),(1,)),_m(Uint8,(Z,HKV*D),(HKV*D,1)),_m(Uint8,(Z,HKV*D),(HKV*D,1)),_m(Float32,Q,(HKV*SPLITS*M*D,SPLITS*M*D,M*D,D,1)),_m(Float32,Q[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_m(Float32,Q[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_m(Int32,(ag,),(1,),align=4),_m(BFloat16,(I,L,HQ*D),(L*HQ*D,HQ*D,1)),Float32(0.0),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),WINDOW,P,HQ,HKV,PREFETCH,PLANT,options="--enable-tvm-ffi")
  _sz(F)
 return _hu[F],F
_rO={(8,2048):(_k,_bC+7,1,_l7),}
def _BD(data):
 I=data["config"]
 F=_v1s_ow_TABLE.get((I["q_len"],I["window"]))if I["batch"]==1 else None
 if F is None or not _ii(data,F[1]):
  return _bk(data)
 return _BC(data,F,*_fY(data,F[1][5]))
def _Di(L,window,cfg,width):
 assert cfg["batch"]==1 and(L,window)in _v1s_ow_TABLE,("no wgmma one-launch instance",L,window,cfg["batch"])
 return _BD
_sy=(8,2048,1,80008)
def _Dh():
 I,F,N,O=_sy
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _Di(I,F,Q,O)
_tk=_aE("mul")
_tj=_aE("add")
_nj=1<<22
def _yP(sem):
 @dsl_user_op
 def f(addr:Int64,old:Int32,*,loc=None,ip=None):
  _r(None,[_i(addr,Int64),_i(old,Int32)],"{\n\t.reg .pred p;\n\t.reg .b32 v, x, i;\n\tmov.b32 i, 0;\n"f"OL_SPIN:\n\tld.{sem}.gpu.global.b32 v, [$0];\n\txor.b32 x, v, $1;\n\t""and.b32 x, x, 0x80000000;\n\tsetp.ne.b32 p, x, 0;\n\t@p bra.uni OL_DONE;\n\tadd.s32 i, i, 1;\n\t"f"setp.lt.s32 p, i, {_nj};\n\t@p bra.uni OL_SPIN;\n\ttrap;\nOL_DONE:\n\t}}","l,r",side_effects=True)
 return f
_jX=_mj("release")
_km=_gb("release")
_lK=_yP("acquire")
_fw={}
_hp=None
def _oU():
 global _hp
 if _hp is None:
  _hp=torch.zeros(_o,dtype=torch.int32,device="cuda")
  torch.cuda.synchronize()
 return _hp
def _sv(key):
 if key not in _fw:
  _fw[key]=len(_fw)*BK
  assert _fw[key]+BK<=_o
 return _fw[key]
_rL=math.log2(math.e)
def _Bz(data,inst,part_o,part_m,part_l,out,ctr=None):
 V,Q=inst
 F=data["config"]
 Z,O,d=_ab
 N=F["batch"]*F["q_len"]
 if ctr is None:
  assert Q[9]not in("trace","tracenc"),"a trace launch writes stamps past its counters: pass its own ctr"
  I=_sv(Q)
  ctr=_oU()[I:I+BK]
 V(data["qkv"].contiguous().view(N,-1),data["positions"],data["cache_loc"],data["cache_seqlens"],data["page_table"],data["k_scale"].view(1),data["v_scale"].view(1),data["k_cache"].view(torch.uint8).view(-1,O*d),data["v_cache"].view(torch.uint8).view(-1,O*d),part_o,part_m,part_l,ctr,out,F["sm_scale"]*F["qk_scale_factor"]*_rL,float(F["rope_theta"]))
 return out
_dD=_a*_a
_nk=_a*_k
_pK=1.0/256
_ku=float("-inf")
_qN=(None,"early","nowait","relaxed","trace","tracekv")
_hq=_a*32*8
_gg=2*12*8*10
_v1f_ow_Cfg=collections.namedtuple("_v1f_ow_Cfg","NS LA RB")
_bU=_v1f_ow_Cfg(NS=8,LA=7,RB=16)
assert _bU.LA<_bU.NS and _bU.RB>=2*_bU.LA and _bU.RB&(_bU.RB-1)==0
_pJ=550
def _kv(HPC):
 return 128*(1+HPC)
def _tQ(ctas,HPC):
 F=_kv(HPC)//8
 N=[I for I in(1,2,4,8)if F%I==0 and(F//I)%4==0]
 for I in N:
  if _nk//I<=ctas:
   return I
 return N[-1]
@cute.jit
def _pL(ring:Int32,pt_row:Int64,tile:Int32,c0:Int32,lim:Int32,tid:Int32,P:cutlass.Constexpr):
 if tid<BK:
  F=c0+tile*BK+tid
  N=Int32(F<lim)
  I=F
  _dN(ring+((tile&(_bU.RB-1))*BK+tid)*4,pt_row+Int64(I*N)*4,N*4)
@cute.jit
def _z2(kbase:Int32,vbase:Int32,ring:Int32,kc:Int64,vc:Int64,tile:Int32,c0:Int32,seq:Int32,c1:Int32,tid:Int32,h:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,HPC:cutlass.Constexpr):
 SH=3 if const_expr(HPC==2)else 2
 Y=BK*(1<<SH)//128
 ch=tid&7
 I=tid>>SH
 Q=(tile%_bU.NS)*(BK*_c)+I*_c+((ch^(I&7))<<4)
 ae=ring+(tile&(_bU.RB-1))*(BK*4)
 F=BK//Y
 Z=[_n(ae+(I+F*u)*4)for u in range(Y)]
 al=cutlass.min(seq,c1)
 for u in cutlass.range_constexpr(Y):
  O=c0+tile*BK+I+F*u
  am=Z[u]
  N=Int32(O<al)
  go=N|Int32(O>=c1)
  V=Int64(am*N)*(HKV*BK)+ch*16
  _eX(kbase+Q+u*F*_c,kc+V,N*16,go)
  _eX(vbase+Q+u*F*_c,vc+V,N*16,go)
@cute.jit
def _xU(mK:cute.Tensor,mV:cute.Tensor,ring:Int32,pt_row:Int64,kbase:Int32,vbase:Int32,full:Int32,empty:Int32,tid:Int32,h:Int32,c0:Int32,seq:Int32,c1:Int32,ntiles:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr,HPC:cutlass.Constexpr):
 C=_bU
 _a4()
 _M(Int32(1),Int32(128))
 N=mK.iterator.toint()
 O=mV.iterator.toint()
 for i in cutlass.range(ntiles,unroll=1):
  if i+C.LA<ntiles:
   _pL(ring,pt_row,i+C.LA,c0,c1,tid,P)
  if i>=C.LA:
   _h(full+((i-C.LA)%C.NS)*8,((i-C.LA)//C.NS)&1)
  if i>=C.NS:
   _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
  _z2(kbase,vbase,ring,N,O,i,c0,seq,c1,tid,h,HKV,P,HPC)
  _Y(full+(i%C.NS)*8)
@cute.jit
def _sx(acc:cute.Tensor,kt:Int32,t:Int32,w:Int32,seq:Int32,c1:Int32,WINDOW:cutlass.Constexpr):
 for N in cutlass.range_constexpr(2):
  j=2*w+N
  O=cutlass.min(c1-1,seq+j)
  Q=Int32(0)
  for c in cutlass.range_constexpr(BK//8):
   for I in cutlass.range_constexpr(2):
    F=kt+2*t+I+8*c
    i=I+2*N+4*c
    acc[i]=_bj(Int32(F<=O)&Int32(F>=Q),acc[i])
@cute.jit
def _nM(kt:Int32,seq:Int32,c1:Int32,WINDOW:cutlass.Constexpr)->Int32:
 F=Int32(kt+BK>cutlass.min(c1,seq+1))
 return F
@cute.jit
def _nN(w,sc:Int32,ROPE:cutlass.Constexpr):
 x=[]
 for i in cutlass.range_constexpr(4):
  O,N=_bc(w[i])
  x+=[O,N]
 I=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  I=I+_f(I,Int32(4>>m))
 Q=_bf(_tj(I*Float32(1.0/BK),Float32(_at)))
 y=[_tk(v,Q)for v in x]
 return x,y
@cute.jit
def _BB(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,theta:Float32,ks:Float32,vs:Float32,q_ptr,scb:Int32,h:Int32,tw:Int32,b:Int32,ctr:Int64,cta:Int32,trc:Int32,WINDOW:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,TRACE:cutlass.Constexpr):
 Q=WINDOW>0
 W=(2*HQ+2*HKV)*BK
 Z=_g(mQKV)
 N=b*_a
 ak=Int32(2)+h
 qw=[]
 for u in cutlass.range_constexpr(4):
  r=(u*128+tw)>>3
  V=tw&7
  aw=Z+((Int64(N+(r>>3))*W+(h*_a+(r&7))*BK+8*V)*2)
  qw.append(_dV(aw))
 jn=tw>>4
 I=(tw>>3)&1
 c8=tw&7
 aq=_dV(Z+((Int64(N+jn)*W+(HQ+I*HKV+h)*BK+8*c8)*2))
 am=_cr(_g(mLoc)+Int64(N+jn)*8)
 ae=scb+h*_hq
 Y=q_ptr.toint()+h*(_dD*BK)
 for u in cutlass.range_constexpr(4):
  r=(u*128+tw)>>3
  V=tw&7
  _,y=_nN(qw[u],ae+((r>>3)*32+4*V)*8,Q)
  _dv(Y+r*BK+(((V>>1)^((r>>1)&3))<<4)+(V&1)*8,_O(y[0],y[1],y[2],y[3]),_O(y[4],y[5],y[6],y[7]))
 xn,yn=_nN(aq,ae+(jn*32+4*c8)*8,Q)
 O=_cY(I,vs,ks)
 rs=_bm(O)
 F=[_b_(_cY(I,xn[i],yn[i]),O,rs)for i in range(8)]
 an=_O(F[0],F[1],F[2],F[3])
 ap=_O(F[4],F[5],F[6],F[7])
 _j()
 _M(ak,Int32(128))
 return an,ap,am
@cute.jit
def _xT(mK:cute.Tensor,mV:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,sl2:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK:cute.Tensor,sVt:cute.Tensor,sQ:cute.Tensor,kbase:Int32,vbase:Int32,vtbase:Int32,full:Int32,empty:Int32,h:Int32,tw:Int32,b:Int32,split:Int32,seq:Int32,c0:Int32,c1:Int32,ntiles:Int32,nw0:Int32,nw1:Int32,loc:Int64,ctr:Int64,cta:Int32,trc:Int32,WINDOW:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,TRACE:cutlass.Constexpr,TILE0:cutlass.Constexpr,DEPHASE:cutlass.Constexpr=0):
 NS=_bU.NS
 w=tw>>5
 V=tw&31
 g=V>>2
 t=V&3
 ah=Int32(2)+h
 jn=tw>>4
 ag=(tw>>3)&1
 c8=tw&7
 p=seq+jn
 if Int32(p>=c0)&Int32(p<c1):
  au=_g(mK)+Int64(ag)*(_g(mV)-_g(mK))
  _al(au+loc*(HKV*BK)+Int64(h*BK+8*c8),nw0,nw1)
 O=tiled_mma_qk.get_slice(tw)
 N=tiled_mma_pv.get_slice(tw)
 ap=O.make_fragment_B(O.partition_B(sK))
 aq=O.make_fragment_A(O.partition_A(sQ))
 aj=N.make_fragment_B(N.partition_B(sVt))
 ae=N.make_fragment_A(N.partition_shape_A((_dD,BK)))
 I=cute.make_rmem_tensor(O.partition_shape_C((_dD,BK)),Float32)
 F=cute.make_rmem_tensor(N.partition_shape_C((_dD,_I)),Float32)
 Z=cute.make_rmem_tensor((2,),Float32)
 Q=cute.make_rmem_tensor((2,),Float32)
 for i in cutlass.range_constexpr(cute.size(F)):
  F[i]=Float32(0.0)
 for v1 in cutlass.range_constexpr(2):
  Z[v1]=Float32(_ku)
 Y=vtbase+h*(_b*_I*BK)
 _h(full,Int32(0))
 if const_expr(DEPHASE>0):
  if Int32(h==1)&Int32(ntiles>=_e):
   _yQ(Int32(DEPHASE))
 _ky(kbase,vbase,Int32(0),c0,seq,c1,jn,ag,c8,h,nw0,nw1,ah)
 _cF(tiled_mma_qk,I,aq,ap,h,Int32(0))
 _gJ(vbase,Y,h,w,V)
 _j()
 warpgroup.wait_group(0)
 if V==0:
  _J(empty)
 if _nM(c0,seq,c1,WINDOW)!=0:
  _sx(I,c0,t,w,seq,c1,WINDOW)
 _kz(I,Z,Q,sl2)
 _M(ah,Int32(128))
 _bn(I,ae)
 for it in cutlass.range(1,ntiles,unroll=1):
  s=it%NS
  kt=c0+it*BK
  _h(full+s*8,(it//NS)&1)
  _ky(kbase,vbase,s,kt,seq,c1,jn,ag,c8,h,nw0,nw1,ah)
  _cF(tiled_mma_qk,I,aq,ap,h,s)
  _gJ(vbase+s*(BK*_c),Y+(it&1)*(_I*BK),h,w,V)
  _cS(tiled_mma_pv,F,ae,aj,_b*h+((it-1)&1))
  warpgroup.wait_group(1)
  if V==0:
   _J(empty+s*8)
  if _nM(kt,seq,c1,WINDOW)!=0:
   _sx(I,kt,t,w,seq,c1,WINDOW)
  _kz(I,Z,Q,sl2)
  warpgroup.wait_group(0)
  _j()
  _M(ah,Int32(128))
  if _aC(cutlass.min(Q[0],Q[1]))!=0:
   _cP(F,Q)
  _bn(I,ae)
 _cS(tiled_mma_pv,F,ae,aj,_b*h+((ntiles-1)&1))
 warpgroup.wait_group(0)
 az=((b*HKV+h)*SPLITS+split)*_dD+16*w+g
 sc=Float32(_pK)
 for v1 in cutlass.range_constexpr(2):
  am=az+8*v1
  aC=mO.iterator.toint()+Int64(am)*(BK*4)+t*16
  for cp in cutlass.range_constexpr(4):
   e=2*v1+8*cp
   _bx(aC+cp*64,F[e]*sc,F[e+4]*sc,F[e+1]*sc,F[e+5]*sc)
  if t==0:
   _bw(mM.iterator.toint()+Int64(am)*4,Z[v1])
   _bw(mL.iterator.toint()+Int64(am)*4,F[2*v1+32]*sc)
@cute.jit
def _nl(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mOut:cute.Tensor,sg,vs:Float32,b:Int32,grp:Int32,ns:Int32,red:Int32,tid:Int32,PR:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,NT:cutlass.Constexpr):
 SL=NT//8//PR
 aA=SL//4
 K=(SPLITS+SL-1)//SL
 M=_dD
 gi=tid>>3
 dg=tid&7
 ag=tid>>5
 ak=tid&31
 ay=gi%SL
 ax=grp*PR+gi//SL
 hq=ax%HQ
 j=ax//HQ
 r=j*_a+hq%_a
 aL=hq//_a
 au=((b*HKV+aL)*SPLITS+ay)*M+r
 aq=_g(mM)+Int64(au)*4
 ap=_g(mL)+Int64(au)*4
 ah=_g(mO)+(Int64(au)*BK+4*dg)*4
 Q=Float32(_ku)
 O=Float32(0.0)
 ms,ls,os,Z=[],[],[],[]
 for k in cutlass.range_constexpr(K):
  Y=Int32(ay+k*SL<ns)
  ae=Int64(k*SL*M)
  Z.append(Y)
  ms.append(_fL(aq+ae*4,Y,Q))
  ls.append(_fL(ap+ae*4,Y,O))
  os.append(list(_bp(ah+ae*(BK*4),Y))+list(_bp(ah+ae*(BK*4)+128,Y)))
 mx=_f_(ms)
 for N in(8,16):
  mx=_N(mx,_f(mx,Int32(N)))
 I=[O]*8
 F=O
 for k in cutlass.range_constexpr(K):
  wk=_ay(_N(ms[k]-mx,Q))
  F=F+wk*_cY(Z[k],ls[k],O)
  for i in cutlass.range_constexpr(8):
   I[i]=I[i]+wk*_cY(Z[k],os[k][i],O)
 for N in(8,16):
  F=F+_f(F,Int32(N))
  for i in cutlass.range_constexpr(8):
   I[i]=I[i]+_f(I[i],Int32(N))
 if ak<8:
  at=red+((ag*8+dg)*10)*4
  _ax(at,mx)
  _ax(at+4,F)
  for i in cutlass.range_constexpr(8):
   _ax(at+8+4*i,I[i])
 cute.arch.barrier()
 if ag%aA==0:
  NQ=aA//4
  q=ak>>3
  aD=[_aa(red+(((ag+q+4*v)*8+dg)*10)*4)for v in range(NQ)]
  mr=_f_(list(aD))
  mu=_W(mr)
  F=O
  I=[O]*8
  for v in cutlass.range_constexpr(NQ):
   at=red+(((ag+q+4*v)*8+dg)*10)*4
   wv=_ay(_N(aD[v]-mu,Q))
   F=F+wv*_aa(at+4)
   for i in cutlass.range_constexpr(8):
    I[i]=I[i]+wv*_aa(at+8+4*i)
  for N in(8,16):
   mr,F,I=_u8(mr,F,I,_f(mr,Int32(N)),_f(F,Int32(N)),[_f(I[i],Int32(N))for i in range(8)])
  aK=vs*_dK(F)
  o=[_a9(I[i]*aK)for i in range(8)]
  ss=o[0]*o[0]
  for i in cutlass.range_constexpr(1,8):
   ss=cute.math.fma(o[i],o[i],ss)
  for N in(4,2,1):
   ss=ss+_f(ss,Int32(N))
  aG=_bf(cute.math.fma(ss,1.0/BK,_at))
  y=[(o[i]*aG)*sg[i]for i in range(8)]
  if ak<8:
   aB=_g(mOut)+((Int64(b)*(_a*HQ)+ax)*BK+4*dg)*2
   _al(aB,_v(y[0],y[1]),_v(y[2],y[3]))
   _al(aB+64,_v(y[4],y[5]),_v(y[6],y[7]))
def _u8(m,l,a,m2,l2,a2):
 F=_N(m,m2)
 I=_W(F)
 s=_ay(m-I)
 N=_ay(m2-I)
 return F,l*s+l2*N,[a[i]*s+a2[i]*N for i in range(len(a))]
@cute.jit
def _lL(g01,g23):
 F=list(_t(g01[0]))+list(_t(g01[1]))+list(_t(g23[0]))+list(_t(g23[1]))
 return[_bG(F[i])for i in range(8)]
@cute.jit
def _sw(qkv:Int64,b:Int32,grp:Int32,tid:Int32,PR:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,NT:cutlass.Constexpr):
 I=grp*PR+(tid>>3)//(NT//8//PR)
 W=(2*HQ+2*HKV)*BK
 F=qkv+(Int64(b*_a+I//HQ)*W+(HQ+2*HKV)*BK+(I%HQ)*BK+4*(tid&7))*2
 return _in(F),_in(F+64)
@cute.kernel
def _z3(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mCtr:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,chunk:Int32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK_layout:cute.ComposedLayout,sVt_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,PREFETCH:cutlass.Constexpr,PLANT:cutlass.Constexpr,HPC:cutlass.Constexpr):
 _H()
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 C=_bU
 aR=WINDOW>0
 al=PLANT in("trace","tracekv")
 NT=_kv(HPC)
 PR=_tQ(SPLITS*(2//HPC),HPC)
 NG=_nk//PR
 F,_,_=cute.arch.thread_idx()
 O,b,z=cute.arch.block_idx()
 I,nb,nz=cute.arch.grid_dim()
 aG=b*I+O
 rc=z*I+O
 aO=Int32(F==128)&Int32(z==0)
 Z=_g(mCtr)
 N=cutlass.memory.SmemAllocator()
 Y=N.allocate_array(Uint8,num_elems=C.NS*BK*_c,byte_alignment=1024)
 ap=N.allocate_array(Uint8,num_elems=C.NS*BK*_c,byte_alignment=1024)
 ah=N.allocate_array(Uint8,num_elems=2*_b*_I*BK,byte_alignment=1024)
 an=N.allocate_array(Uint8,num_elems=2*_dD*BK,byte_alignment=1024)
 aB=N.allocate_array(Int32,num_elems=C.RB*BK,byte_alignment=16).toint()
 ax=N.allocate_array(Int64,num_elems=2*C.NS,byte_alignment=8).toint()
 a8=N.allocate_array(Uint8,num_elems=2*_hq,byte_alignment=16).toint()
 aM=N.allocate_array(Float32,num_elems=_gg,byte_alignment=16).toint()
 ak=ax
 V=ax+C.NS*8
 aj=ah.toint()
 wg=cute.arch.make_warp_uniform(F//128)
 n=_ev(_g(mLen)+Int64(b)*4)
 ks=_bo(_g(mKs))
 vs=_bo(_g(mVs))
 aW,aX=_sw(_g(mQKV),b,cutlass.min(rc,Int32(NG-1)),F,PR,HQ,HKV,NT)
 aq=mPT.shape[1]
 ag=_g(mPT)+Int64(b)*Int64(aq)*4
 if const_expr(not aR):
  if wg==0:
   aF=O*chunk
   aT=cutlass.min(aF+chunk,aq*P)
   for u in cutlass.range_constexpr(C.LA):
    _pL(aB,ag,Int32(u),aF,aT,F,P)
 if F==0:
  for s in cutlass.range_constexpr(C.NS):
   _L(ak+s*8,Int32(128))
   _L(V+s*8,Int32(4*HPC))
  _bI()
 if F<128:
  am=8*BK//16
  for k in cutlass.range_constexpr(-(-2*_b*am//128)):
   i=k*128+F
   if i<2*_b*am:
    _dP(aj+(i//am)*(_I*BK)+64*BK+(i%am)*16,Int32(_e5))
  _j()
 cute.arch.sync_threads()
 h=z
 if const_expr(HPC==2):
  h=wg-1
 aK=Int32(0)
 aL=Int32(0)
 aJ=Int64(0)
 if wg!=0:
  aK,aL,aJ=_BB(mQKV,mPos,mLoc,theta,ks,vs,an,a8,h,F-128*wg,b,Z,aG,aO,WINDOW,HQ,HKV,al)
 aN=n-_a
 aI=Int32(0)
 c0=aI+O*chunk
 c1=cutlass.min(n,c0+chunk)
 ae=(cutlass.max(c1-c0,Int32(0))+BK-1)//BK
 ns=(n-aI+chunk-1)//chunk
 if c0<n:
  if wg==0:
   _xU(mK,mV,aB,ag,Y.toint(),ap.toint(),ak,V,F,z,c0,aN,c1,ae,HKV,P,WINDOW,HPC)
  else:
   sK=cute.make_tensor(cute.recast_ptr(Y,sK_layout.inner,dtype=_u),sK_layout.outer)
   a7=cute.make_tensor(cute.recast_ptr(ah,sVt_layout.inner,dtype=_u),sVt_layout.outer)
   sQ=cute.make_tensor(cute.recast_ptr(an,sQ_layout.inner,dtype=_u),sQ_layout.outer)
   _xT(mK,mV,mO,mM,mL,scale_log2*ks,tiled_mma_qk,tiled_mma_pv,sK,a7,sQ,Y.toint(),ap.toint(),aj,ak,V,h,F-128*wg,b,O,aN,c0,c1,ae,aK,aL,aJ,Z,aG,aO,WINDOW,HKV,SPLITS,al,PLANT=="trace",_pJ if HPC==2 and WINDOW==0 else 0)
 if const_expr(PLANT!="early"):
  cute.arch.sync_threads()
 Q=Int32(rc<NG)
 if F==32:
  aE=_U(Int32(rc==0)&Int32(b==0),_oD(I*nb*nz),Int32(1))
  if Q!=0:
   a6=_jX(Z,aE)
   if const_expr(PLANT!="nowait"):
    _lK(Z,a6)
  else:
   _km(Z,aE)
 sg=_lL(aW,aX)
 cute.arch.sync_threads()
 if Q!=0:
  _nl(mO,mM,mL,mOut,sg,vs,b,rc,ns,aM,F,PR,HQ,HKV,SPLITS,NT)
  ay=Int32(1)
  for aH in cutlass.range(rc+I*nz,NG,I*nz,unroll=1):
   aY,aZ=_sw(_g(mQKV),b,aH,F,PR,HQ,HKV,NT)
   _nl(mO,mM,mL,mOut,_lL(aY,aZ),vs,b,aH,ns,aM+ay*(_gg*2),F,PR,HQ,HKV,SPLITS,NT)
   ay=1-ay
def _iS():
 C=_bU
 return(2*C.NS*BK*_c+2*_b*_I*BK+2*_dD*BK+C.RB*BK*4+2*C.NS*8+2*_hq+_gg*4+1024+64)
@cute.jit
def _z4(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mCtr:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,stream,L:cutlass.Constexpr,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,MERGE:cutlass.Constexpr,PREFETCH:cutlass.Constexpr,PLANT:cutlass.Constexpr,HPC:cutlass.Constexpr):
 C=_bU
 K=cute.nvgpu.OperandMajorMode.K
 ag=warpgroup.OperandSource.RMEM
 I=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_dD,BK))
 F=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_dD,_I),a_source=ag)
 O=warpgroup.SmemLayoutAtomKind
 V=cute.tile_to_shape(warpgroup.make_smem_layout_atom(O.K_SW128,_u),(BK,_c,C.NS),(0,1,2))
 Q=cute.tile_to_shape(warpgroup.make_smem_layout_atom(O.K_SW64,_u),(_I,BK,2*_b),(0,1,2))
 Y=cute.tile_to_shape(warpgroup.make_smem_layout_atom(O.K_SW64,_u),(_dD,BK,2),(0,1,2))
 Z=mPT.shape[1]*P
 N=cutlass.max((Z+(SPLITS-1))//SPLITS,Int32(BK))
 ae=(Z+N-1)//N
 _z3(mQKV,mPos,mLoc,mLen,mPT,mKs,mVs,mK,mV,mO,mM,mL,mCtr,mOut,scale_log2,theta,N,I,F,V,Q,Y,WINDOW,P,HQ,HKV,SPLITS,PREFETCH,PLANT,HPC).launch(use_pdl=True,grid=(ae,mLen.shape[0],2//HPC),block=(_kv(HPC),1,1),smem=_iS(),stream=stream,min_blocks_per_mp=1,preferred_smem_carveout=100)
_hr={}
def _Cv(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE=None,PREFETCH=1,PLANT=None,HPC=1):
 MERGE=MERGE or _bl
 F=(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,_nm,HPC)
 if F not in _hr:
  assert L==_a and HQ==_k and HKV==2 and WINDOW in(0,2048)and P>=1,F
  assert MERGE==_bl and PREFETCH in(0,1)and PLANT in _qN and HPC in(1,2),F
  assert SPLITS*(2//HPC)<=_ad,(F,"the grid must fit in one wave")
  assert _iS()+2048<=228*1024,(F,_iS())
  M,D=L*_a,BK
  N,Y,I,Q,ae=(cute.sym_int()for _ in range(5))
  W=(2*HQ+2*HKV)*D
  O=(I,HKV,SPLITS,M,D)
  _hr[F]=cute.compile(_z4,_m(BFloat16,(N,W),(W,1)),_m(Int64,(N,),(1,)),_m(Int64,(N,),(1,)),_m(Int32,(I,),(1,)),_m(Int32,(I,Q),(Q,1)),_m(Float32,(1,),(1,)),_m(Float32,(1,),(1,)),_m(Uint8,(Y,HKV*D),(HKV*D,1)),_m(Uint8,(Y,HKV*D),(HKV*D,1)),_m(Float32,O,(HKV*SPLITS*M*D,SPLITS*M*D,M*D,D,1)),_m(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_m(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_m(Int32,(ae,),(1,),align=4),_m(BFloat16,(I,L,HQ*D),(L*HQ*D,HQ*D,1)),Float32(0.0),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MERGE,PREFETCH,PLANT,HPC,options="--enable-tvm-ffi")
  _sv(F)
 return _hr[F],F
@dsl_user_op
def _yQ(clocks:Int32,*,loc=None,ip=None):
 _r(None,[_i(clocks,Int32)],"{\n\t.reg .u64 t0, t1, n;\n\t.reg .pred p;\n\tcvt.u64.u32 n, $0;\n\tmov.u64 t0, %clock64;\n\tSPIN1:\n\t""mov.u64 t1, %clock64;\n\tsub.u64 t1, t1, t0;\n\tsetp.lt.u64 p, t1, n;\n\t@p bra SPIN1;\n\t}","r",side_effects=True)
_rM={(8,0):(128,1280,2,None),}
def _BA(data):
 I=data["config"]
 F=_v1f_ow_TABLE.get((I["q_len"],I["window"]))if I["batch"]==1 else None
 if F is None or not _ii(data,F[1]):
  return _bk(data)
 return _Bz(data,F,*_fY(data,F[1][5]))
def _Dg(L,window,cfg,width):
 assert cfg["batch"]==1 and(L,window)in _v1f_ow_TABLE,("no wgmma one-launch instance",L,window,cfg["batch"])
 return _BA
_su=(8,0,1,80008)
def _Df():
 I,F,N,O=_su
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _Dg(I,F,Q,O)
from cutlass import Float32,Int32,Int64,const_expr,Uint8
_d9=_aE("mul")
_ne=_aE("add")
_sq=_aE("sub")
_cX=_a*_a
_v16s_av_Cfg=collections.namedtuple("_v16s_av_Cfg","NS LA RB OCC PREG CREG LREG")
_oS=_v16s_av_Cfg(NS=8,LA=2,RB=16,OCC=1,PREG=40,CREG=232,LREG=168)
_jU=float("-inf")
assert BK in(64,128)
_jV={1:_oS,2:_v16s_av_Cfg(NS=8,LA=2,RB=16,OCC=1,PREG=32,CREG=112,LREG=96)}
_dQ=_jV[1]
_hb=_a*16
_b4=11
_nL={2:66,3:39,4:30,5:22,6:17,7:15,8:15}
_jd={}
def _dX(splits):
 return 1
assert all((C.NS,C.LA,C.RB,C.OCC)==(_dQ.NS,_dQ.LA,_dQ.RB,1)and C.PREG*128+C.CREG*256*np_==C.LREG*_g4(np_)for np_,C in _jV.items())
def _dB(splits):
 return-(-_hb//splits)
def _mq(splits):
 C=_dQ
 F=_dB(splits)
 return(2*C.NS*BK*_c+2*_dX(splits)*_b*_I*BK+2*_cX*BK+C.RB*BK*4+2*C.NS*8+splits*F*(BK+2)*4+F*BK*2+4096)
def _ti(cfg):
 I=cfg["batch"]*(cfg["num_kv_heads"]//2)
 N=-(-(cfg["window"]+_a-1)//BK)
 F=1
 for s in range(2,min(_a,N)+1):
  if I<=_nL[s]:
   F=s
 return F,(F,cfg["batch"],cfg["num_kv_heads"]//2)
@cute.jit
def _ng(w,sn:Float32,cs:Float32,c:Int32):
 x=[]
 for i in cutlass.range_constexpr(4):
  V,Q=_bc(w[i])
  x+=[V,Q]
 I=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  I=I+_f(I,Int32(4>>m))
 r=_bf(_ne(I*Float32(1.0/BK),Float32(_at)))
 n=[_d9(v,r)for v in x]
 y=[]
 for j in cutlass.range_constexpr(4):
  s=_Z(sn,c*4+j)
  N=_Z(cs,c*4+j)
  e,o=n[2*j],n[2*j+1]
  y+=[_sq(_d9(e,N),_d9(o,s)),_ne(_d9(e,s),_d9(o,N))]
 return x,y
@cute.jit
def _xO(w,pos:Int64,loc:Int64,mK:cute.Tensor,mV:cute.Tensor,ks:Float32,vs:Float32,inv_freq:Float32,lane:Int32,store:Int32,HKV:cutlass.Constexpr):
 sn,Y=_dq(_d9(_cQ(pos),inv_freq))
 x,y=_ng(w,sn,Y,lane&7)
 F=lane<16
 V=Float32(cutlass.select_(F,ks,vs))
 rs=_bm(V)
 q=[_b_(Float32(cutlass.select_(F,y[i],x[i])),V,rs)for i in range(8)]
 Q=_O(q[0],q[1],q[2],q[3])
 O=_O(q[4],q[5],q[6],q[7])
 Z=mK.iterator.toint()
 N=mV.iterator.toint()+Int64(Int32(F))*(Z-mV.iterator.toint())
 if store!=0:
  _al(N+loc*(HKV*BK)+Int64((lane&15)*8),Q,O)
 return Q,O
@cute.jit
def _uo(mQKV:cute.Tensor,mPos:cute.Tensor,b:Int32,kvh:Int32,tw:Int32,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,NP:cutlass.Constexpr):
 F=(2*HQ+2*HKV)*BK
 O,N=[],[]
 for u in cutlass.range_constexpr(_cX*BK//8//(128*NP)):
  i=u*(128*NP)+tw
  r=i>>3
  I=b*_a+(r>>3)
  O.append(_dV(mQKV.iterator.toint()+(Int64(I)*F+(kvh*_a+(r&7))*BK+8*(i&7))*2))
  N.append(_cr(mPos.iterator.toint()+Int64(I)*8))
 return O,N
@cute.jit
def _xP(ws,ps,qbase:Int32,inv_freq:Float32,tw:Int32,NP:cutlass.Constexpr):
 for u in cutlass.range_constexpr(_cX*BK//8//(128*NP)):
  i=u*(128*NP)+tw
  r=i>>3
  I=i&7
  O,N=_dq(_d9(_cQ(ps[u]),inv_freq))
  _,y=_ng(ws[u],O,N,I)
  _dv(qbase+r*BK+(((I>>1)^((r>>1)&3))<<4)+(I&1)*8,_a8(_aQ(y[0],y[1]),_aQ(y[2],y[3])),_a8(_aQ(y[4],y[5]),_aQ(y[6],y[7])))
@cute.jit
def _u4(mQKV:cute.Tensor,gate:Int32,b:Int32,split:Int32,tw:Int32,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 I=_dB(SPLITS)
 N=(2*HQ+2*HKV)*BK
 O=256*_dX(SPLITS)
 for k in cutlass.range_constexpr(-(-I*8//O)):
  c=k*O+tw
  Q=c>>3
  F=split*I+Q
  if(Int32(Q<I)&Int32(F<_hb))!=0:
   V=(Int64(b*_a+F//HQ)*N+(HQ+2*HKV)*BK+(F%HQ)*BK+(c&7)*8)*2
   _aZ(gate+c*16,mQKV.iterator.toint()+V,Int32(16))
@cute.jit
def _AM(acc_O:cute.Tensor,mrun:cute.Tensor,stage:Int32,mls:Int32,split:Int32,h:Int32,w:Int32,g:Int32,t:Int32,SPLITS:cutlass.Constexpr):
 F=_dB(SPLITS)
 for I in cutlass.range_constexpr(2):
  N=(2*w+I)*16+8*h+g
  o=N//F
  V=split*F+N-o*F
  Q=_cA(stage+V*(BK*4)+t*16,o)
  for O in cutlass.range_constexpr(4):
   e=2*I+8*O
   _jj(Q+O*64,acc_O[e],acc_O[e+4],acc_O[e+1],acc_O[e+5])
  if t==0:
   _ji(_cA(mls+V*8,o),mrun[I],acc_O[2*I+32])
def _nf(tw:Int32,pss:int,SPLITS:int):
 return(tw>>5)*4+pss*32*_dX(SPLITS)<_dB(SPLITS)
@cute.jit
def _th(sg:cute.Tensor,gate:Int32,tw:Int32,SPLITS:cutlass.Constexpr):
 Q=_dB(SPLITS)
 O=32*_dX(SPLITS)
 V=tw&7
 for F in cutlass.range_constexpr(-(-Q//O)):
  if _nf(tw,F,SPLITS):
   Y=cutlass.min(F*O+(tw>>3),Q-1)
   I=_ey(gate+Y*(BK*2)+V*8)
   N=_ey(gate+Y*(BK*2)+64+V*8)
   Z=list(_t(I[0]))+list(_t(I[1]))+list(_t(N[0]))+list(_t(N[1]))
   for i in cutlass.range_constexpr(8):
    sg[F*8+i]=_bG(Z[i])
@cute.jit
def _zT(stage:Int32,mls:Int32,sg:cute.Tensor,mOut:cute.Tensor,vs:Float32,b:Int32,split:Int32,ns:Int32,tw:Int32,SPLITS:cutlass.Constexpr):
 Q=_dB(SPLITS)
 ay=tw>>3
 dg=tw&7
 F=Float32(_jU)
 O=Float32(0.0)
 am=32*_dX(SPLITS)
 for ag in cutlass.range_constexpr(-(-Q//am)):
  if _nf(tw,ag,SPLITS):
   rl=ag*am+ay
   an=split*Q+rl
   aq=Int32(rl<Q)&Int32(an<_hb)
   rl=cutlass.min(rl,Q-1)
   N,al=[],[]
   for I in cutlass.range_constexpr(SPLITS):
    rs=I*Q+rl
    N.append(list(_ln(mls+rs*8)))
    oa=stage+rs*(BK*4)+dg*16
    al.append(list(_bz(oa))+list(_bz(oa+128)))
   ms=[Float32(cutlass.select_(ns>I,N[I][0],F))for I in range(SPLITS)]
   mx=ms[0]
   for I in cutlass.range_constexpr(1,SPLITS):
    mx=cute.arch.fmax(mx,ms[I])
   Y=cute.make_rmem_tensor((8,),Float32)
   for i in cutlass.range_constexpr(8):
    Y[i]=O
   V=O
   for I in cutlass.range_constexpr(SPLITS):
    ok=ms[I]>F
    wk=_ay(cute.arch.fmax(ms[I]-mx,F))
    V=V+wk*Float32(cutlass.select_(ok,N[I][1],O))
    for i in cutlass.range_constexpr(8):
     Y[i]=Y[i]+wk*Float32(cutlass.select_(ok,al[I][i],O))
   az=vs*_dK(V)
   o=[_a9(Y[i]*az)for i in range(8)]
   ss=o[0]*o[0]
   for i in cutlass.range_constexpr(1,8):
    ss=cute.math.fma(o[i],o[i],ss)
   for aC in(4,2,1):
    ss=ss+_f(ss,Int32(aC))
   aw=_bf(cute.math.fma(ss,1.0/BK,_at))
   y=[(o[i]*aw)*sg[ag*8+i]for i in range(8)]
   if aq!=0:
    ak=mOut.iterator.toint()+((Int64(b)*_hb+an)*BK+4*dg)*2
    _al(ak,_v(y[0],y[1]),_v(y[2],y[3]))
    _al(ak+64,_v(y[4],y[5]),_v(y[6],y[7]))
@cute.jit
def _oT(ring:Int32,pt_row:Int64,tile:Int32,c0:Int32,c1:Int32,tid:Int32,P:cutlass.Constexpr):
 if tid<BK:
  F=c0+tile*BK+tid
  N=Int32(F<c1)
  I=F
  _dN(ring+((tile&(_dQ.RB-1))*BK+tid)*4,pt_row+Int64(I*N)*4,N*4)
@cute.jit
def _yJ(kbase:Int32,vbase:Int32,ring:Int32,kc:Int64,vc:Int64,tile:Int32,c0:Int32,cend:Int32,tid:Int32,pair:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr):
 Z=tid&7
 F=tid>>3
 C=_dQ
 I=(tile%C.NS)*(BK*_c)+F*_c+((Z^(F&7))<<4)
 V=ring+(tile&(C.RB-1))*(BK*4)
 Q=[_n(V+(F+16*u)*4)for u in range(BK//16)]
 for u in cutlass.range_constexpr(BK//16):
  kk=F+16*u
  ae=c0+tile*BK+kk
  ag=Q[u]
  O=Int32(ae<cend)
  N=Int64(ag*O)*(HKV*BK)+pair*_c+Z*16
  _aZ(kbase+I+u*16*_c,kc+N,O*16)
  _aZ(vbase+I+u*16*_c,vc+N,O*16)
@cute.jit
def _wI(mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,ring:Int32,kbase:Int32,vbase:Int32,full:Int32,empty:Int32,tid:Int32,b:Int32,pair:Int32,split:Int32,n:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 C=_dQ
 Z,_,Q,V,F,_=_iU(n,split,WINDOW,SPLITS)
 Y=cutlass.min(V,Z)
 I=mPT.iterator.toint()+Int64(b)*Int64(mPT.shape[1])*4
 for u in cutlass.range_constexpr(C.LA):
  if u<F:
   _oT(ring,I,Int32(u),Q,V,tid,P)
 _a4()
 _M(Int32(1),Int32(128))
 kc=mK.iterator.toint()
 vc=mV.iterator.toint()
 for i in cutlass.range(F,unroll=1):
  if i+C.LA<F:
   _oT(ring,I,i+C.LA,Q,V,tid,P)
  if i>=C.LA:
   _h(full+((i-C.LA)%C.NS)*8,((i-C.LA)//C.NS)&1)
  if i>=C.NS:
   _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
  _yJ(kbase,vbase,ring,kc,vc,i,Q,Y,tid,pair,HKV,P)
  _Y(full+(i%C.NS)*8)
 _ch()
 _dG()
@cute.jit
def _db(barrier_id:Int32,count:Int32):
 cute.arch.inline_ptx("bar.arrive {$r0}, {$r1};",read_only_args=[barrier_id,count])
@cute.jit
def _zU(tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,acc_S:cute.Tensor,acc_O:cute.Tensor,mrun:cute.Tensor,alpha:cute.Tensor,tSrQ:cute.Tensor,tSrK:cute.Tensor,tOrP:cute.Tensor,tOrVt:cute.Tensor,kbase:Int32,vbase:Int32,vtbase:Int32,full:Int32,empty:Int32,h:Int32,p:Int32,w:Int32,lane:Int32,t:Int32,seq:Int32,c0:Int32,c1:Int32,own:Int32,c:Float32,jj:Int32,lo:Int32,hi:Int32,WINDOW:cutlass.Constexpr,NP:cutlass.Constexpr):
 Q=_dQ.NS
 F=BK*_c
 Z=_b*(NP*h+p)
 N=vtbase+Z*(_I*BK)
 V=Int32(_e)+2*h+p
 s=p%Q
 I=c0+p*BK
 if const_expr(NP==1):
  if h==1:
   _db(Int32(_b4),Int32(256))
 _h(full+s*8,(p//Q)&1)
 if I+BK>seq:
  _iT(kbase+s*F,vbase+s*F,I,seq,c1,jj,lane,lo,hi,p)
 _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
 _ba(vbase+s*F,N,h,w,lane)
 _j()
 warpgroup.wait_group(0)
 if lane==0:
  _J(empty+s*8)
 if _cn(I,seq,c1,WINDOW)!=0:
  _e6(acc_S,I,t,w,seq,c1,WINDOW)
 if const_expr(NP==1):
  _M(Int32(_b4)+h,Int32(256))
 _bt(acc_S,mrun,alpha,c)
 if const_expr(NP==1):
  if(Int32(h==0)|Int32(own>1))!=0:
   _db(Int32(_b4+1)-h,Int32(256))
 _M(V,Int32(128))
 _bn(acc_S,tOrP)
 for k in cutlass.range(1,own,unroll=1):
  Y=p+NP*k
  s=Y%Q
  I=c0+Y*BK
  _h(full+s*8,(Y//Q)&1)
  if I+BK>seq:
   _iT(kbase+s*F,vbase+s*F,I,seq,c1,jj,lane,lo,hi,p)
  _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
  _ba(vbase+s*F,N+(k&1)*(_I*BK),h,w,lane)
  _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,Z+((k-1)&1))
  warpgroup.wait_group(1)
  if lane==0:
   _J(empty+s*8)
  if _cn(I,seq,c1,WINDOW)!=0:
   _e6(acc_S,I,t,w,seq,c1,WINDOW)
  if const_expr(NP==1):
   _M(Int32(_b4)+h,Int32(256))
  _bt(acc_S,mrun,alpha,c)
  if const_expr(NP==1):
   if(Int32(h==0)|Int32(k<own-1))!=0:
    _db(Int32(_b4+1)-h,Int32(256))
  warpgroup.wait_group(0)
  _j()
  _M(V,Int32(128))
  if _aC(cutlass.min(alpha[0],alpha[1]))!=0:
   _cP(acc_O,alpha)
  _bn(acc_S,tOrP)
 _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,Z+((own-1)&1))
 warpgroup.wait_group(0)
@cute.jit
def _wG(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK:cute.Tensor,sVt:cute.Tensor,sQ:cute.Tensor,kbase:Int32,vbase:Int32,vtbase:Int32,full:Int32,empty:Int32,stage:Int32,mls:Int32,gate:Int32,tid:Int32,cw:Int32,b:Int32,pair:Int32,split:Int32,n:Int32,WINDOW:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 V=_dX(SPLITS)
 h=cw&1
 p=cw>>1
 ct=tid-128
 tw=ct&127
 w=tw>>5
 N=tw&31
 t=N&3
 aE=pair*2+h
 jj=4*h+w
 tq=p*128+tw
 ws,ps=_uo(mQKV,mPos,b,aE,tq,HQ,HKV,V)
 nw,aq,ap=_jh(mQKV,mPos,mLoc,b*_a+jj,N,HQ,HKV)
 _u4(mQKV,gate,b,split,ct,HQ,HKV,SPLITS)
 ks=_aB(mKs.iterator.toint())
 vs=_aB(mVs.iterator.toint())
 c=scale_log2*ks
 Q=_bm(cute.math.pow(theta,Float32(2*N)*Float32(1.0/BK)))
 ae,_,c0,c1,Y,ns=_iU(n,split,WINDOW,SPLITS)
 an=(Y-p+V-1)//V
 I=tiled_mma_qk.get_slice(tw)
 F=tiled_mma_pv.get_slice(tw)
 ax=I.make_fragment_B(I.partition_B(sK))
 ay=I.make_fragment_A(I.partition_A(sQ))
 am=F.make_fragment_B(F.partition_B(sVt))
 aw=F.make_fragment_A(F.partition_shape_A((_cX,BK)))
 ah=cute.make_rmem_tensor(I.partition_shape_C((_cX,BK)),Float32)
 O=cute.make_rmem_tensor(F.partition_shape_C((_cX,_I)),Float32)
 Z=cute.make_rmem_tensor((2,),Float32)
 aj=cute.make_rmem_tensor((2,),Float32)
 au=Int32(_b)+h
 _xP(ws,ps,sQ.iterator.toint()+h*(_cX*BK),Q,tq,V)
 _j()
 lo=Int32(0)
 hi=Int32(0)
 if(Int32(c0<=ae+jj)&Int32(ae+jj<c1))!=0:
  lo,hi=_xO(nw,aq,ap,mK,mV,ks,vs,Q,N,Int32(p==0),HKV)
 _M(au,Int32(128*V))
 for i in cutlass.range_constexpr(cute.size(O)):
  O[i]=Float32(0.0)
 for v1 in cutlass.range_constexpr(2):
  Z[v1]=Float32(_jU)
 if an>0:
  _zU(tiled_mma_qk,tiled_mma_pv,ah,O,Z,aj,ay,ax,aw,am,kbase,vbase,vtbase,full,empty,h,p,w,N,t,ae,c0,c1,an,c,jj,lo,hi,WINDOW,V)
 _ch()
 if(Int32(Y>0)&Int32(p==0))!=0:
  _AM(O,Z,stage,mls,split,h,w,N>>2,t,SPLITS)
 _a4()
 _dG()
 _M(Int32(_iG),Int32(256*V))
 sg=cute.make_rmem_tensor((8*-(-_dB(SPLITS)//(32*V)),),Float32)
 _th(sg,gate,ct,SPLITS)
 _ch()
 _zT(stage,mls,sg,mOut,vs,b,split,ns,ct,SPLITS)
@cute.kernel
def _yK(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK_layout:cute.ComposedLayout,sVt_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 _H(True)
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 NP=_dX(SPLITS)
 C=_jV[NP]
 ak=_dB(SPLITS)
 I,_,_=cute.arch.thread_idx()
 ae,b,aj=cute.arch.block_idx()
 F=cutlass.memory.SmemAllocator()
 O=F.allocate_array(Uint8,num_elems=C.NS*BK*_c,byte_alignment=1024)
 ag=F.allocate_array(Uint8,num_elems=C.NS*BK*_c,byte_alignment=1024)
 Q=F.allocate_array(Uint8,num_elems=2*NP*_b*_I*BK,byte_alignment=1024)
 am=F.allocate_array(Uint8,num_elems=2*_cX*BK,byte_alignment=1024)
 au=F.allocate_array(Int32,num_elems=C.RB*BK,byte_alignment=16).toint()
 ah=F.allocate_array(cutlass.Int64,num_elems=2*C.NS,byte_alignment=8).toint()
 an=F.allocate_array(Float32,num_elems=SPLITS*ak*BK,byte_alignment=16).toint()
 aw=F.allocate_array(Float32,num_elems=SPLITS*ak*2,byte_alignment=16).toint()
 aq=F.allocate_array(Uint8,num_elems=ak*BK*2,byte_alignment=16).toint()
 n=_aw(mLen.iterator.toint()+Int64(b)*4)
 Y=ah
 N=ah+C.NS*8
 V=Q.toint()
 if I==0:
  for s in cutlass.range_constexpr(C.NS):
   _L(Y+s*8,Int32(128))
   _L(N+s*8,Int32(8))
  _bI()
 if I<128:
  Z=8*BK//16
  for k in cutlass.range_constexpr(-(-2*NP*_b*Z//128)):
   i=k*128+I
   if i<2*NP*_b*Z:
    _dP(V+(i//Z)*(_I*BK)+64*BK+(i%Z)*16,Int32(_e5))
  _j()
 cute.arch.sync_threads()
 _fy()
 sK=cute.make_tensor(cute.recast_ptr(O,sK_layout.inner,dtype=_u),sK_layout.outer)
 ax=cute.make_tensor(cute.recast_ptr(Q,sVt_layout.inner,dtype=_u),sVt_layout.outer)
 sQ=cute.make_tensor(cute.recast_ptr(am,sQ_layout.inner,dtype=_u),sQ_layout.outer)
 wg=cute.arch.make_warp_uniform(I//128)
 if wg==0:
  cute.arch.setmaxregister_decrease(C.PREG)
  _wI(mK,mV,mPT,au,O.toint(),ag.toint(),Y,N,I,b,aj,ae,n,HKV,P,WINDOW,SPLITS)
 else:
  cute.arch.setmaxregister_increase(C.CREG)
  _wG(mQKV,mPos,mLoc,mKs,mVs,mK,mV,mOut,scale_log2,theta,tiled_mma_qk,tiled_mma_pv,sK,ax,sQ,O.toint(),ag.toint(),V,Y,N,an,aw,aq,I,wg-1,b,aj,ae,n,WINDOW,HQ,HKV,SPLITS)
@cute.jit
def _yL(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,stream,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 C=_dQ
 K=cute.nvgpu.OperandMajorMode.K
 Z=warpgroup.OperandSource.RMEM
 I=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_cX,BK))
 F=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_cX,_I),a_source=Z)
 N=warpgroup.SmemLayoutAtomKind
 Q=cute.tile_to_shape(warpgroup.make_smem_layout_atom(N.K_SW128,_u),(BK,_c,C.NS),(0,1,2))
 Y=N.K_SW64
 O=cute.tile_to_shape(warpgroup.make_smem_layout_atom(Y,_u),(_I,BK,2*_dX(SPLITS)*_b),(0,1,2))
 V=cute.tile_to_shape(warpgroup.make_smem_layout_atom(N.K_SW64,_u),(_cX,BK,2),(0,1,2))
 _yK(mQKV,mPos,mLoc,mLen,mPT,mKs,mVs,mK,mV,mOut,scale_log2,theta,I,F,Q,O,V,WINDOW,P,HQ,HKV,SPLITS).launch(use_pdl=True,grid=(SPLITS,mLen.shape[0],HKV//2),block=(_g4(_dX(SPLITS)),1,1),cluster=(SPLITS,1,1),smem=_mq(SPLITS),stream=stream,min_blocks_per_mp=C.OCC,preferred_smem_carveout=100)
def _By(WINDOW,P,HQ,HKV,SPLITS):
 N=(WINDOW,P,HQ,HKV,SPLITS)
 Y=_jd.get(N)
 if Y is None:
  assert WINDOW>0 and HQ==_a*HKV and HKV==2 and 1<=SPLITS<=_a,N
  assert _dB(SPLITS)<=4*32 and _mq(SPLITS)+1024<=228*1024,N
  D=BK
  F,V,I,O=cute.sym_int(),cute.sym_int(),cute.sym_int(),cute.sym_int()
  Q=(2*HQ+2*HKV)*D
  Y=cute.compile(_yL,_z(cutlass.BFloat16,(F,Q),(Q,1)),_z(Int64,(F,),(1,)),_z(Int64,(F,),(1,)),_z(Int32,(I,),(1,)),_z(Int32,(I,O),(O,1)),_z(Float32,(1,),(1,)),_z(Float32,(1,),(1,)),_z(Uint8,(V,HKV*D),(HKV*D,1)),_z(Uint8,(V,HKV*D),(HKV*D,1)),_z(cutlass.BFloat16,(I,_a,HQ*D),(_a*HQ*D,HQ*D,1)),Float32(0.0),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),WINDOW,P,HQ,HKV,SPLITS,options="--enable-tvm-ffi")
  _jd[N]=Y
 return Y
_qL=math.log2(math.e)
def _AN(data,fn,out):
 F=data["config"]
 I,d=F["num_kv_heads"],F["head_dim"]
 fn(data["qkv"].contiguous().view(F["batch"]*_a,-1),data["positions"],data["cache_loc"],data["cache_seqlens"],data["page_table"],data["k_scale"].view(1),data["v_scale"].view(1),data["k_cache"].view(torch.uint8).view(-1,I*d),data["v_cache"].view(torch.uint8).view(-1,I*d),out,F["sm_scale"]*F["qk_scale_factor"]*_qL,float(F["rope_theta"]))
 return out
def _wH(window,cfg):
 I,F,_=_ab
 fns=[_By(window,1,I,F,_ti(dict(cfg,batch=b))[0])for b in range(1,cfg["batch"]+1)]
 def plan(data):
  if not _pV(data,window):
   return _bk(data)
  return _AN(data,fns[min(data["config"]["batch"],len(fns))-1],_tV(data))
 return plan
def _Cu(L,window,cfg,width):
 assert L==8 and window,("verify_onestep serves sliding verify blocks",L,window)
 return _wH(window,cfg)
_rk=(8,2048,16,86008)
def _Ct():
 I,F,N,O=_rk
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _Cu(I,F,Q,O)
_ea=_aE("mul")
_no=_aE("add")
_sE=_aE("sub")
_cZ=_a*_a
_v32s_av_Cfg=collections.namedtuple("_v32s_av_Cfg","NS LA RB OCC PREG CREG LREG")
_oZ=_v32s_av_Cfg(NS=8,LA=2,RB=16,OCC=1,PREG=40,CREG=232,LREG=168)
_j0=float("-inf")
assert BK in(64,128)
_j1={1:_oZ,2:_v32s_av_Cfg(NS=8,LA=2,RB=16,OCC=1,PREG=32,CREG=112,LREG=96)}
_ds=_j1[1]
_hc=_a*16
_nR={2:66,3:39,4:30,5:22,6:17,7:15,8:15}
_kA={b:4 for b in(31,32,33)}
_ms=1<<22
_jg={}
_gN=None
def _nS():
 global _gN
 if _gN is None:
  _gN=torch.zeros(BK,dtype=torch.int32,device="cuda")
  torch.cuda.synchronize()
 return _gN
assert all((C.NS,C.LA,C.RB,C.OCC)==(_ds.NS,_ds.LA,_ds.RB,1)and C.PREG*128+C.CREG*256*np_==C.LREG*_g4(np_)for np_,C in _j1.items())
def _cv(splits):
 return-(-_hc//splits)
def _mt(splits):
 C=_ds
 F=_cv(splits)
 return(2*C.NS*BK*_c+2*_dH(splits)*_b*_I*BK+2*_cZ*BK+C.RB*BK*4+2*C.NS*8+splits*F*(BK+2)*4+F*BK*2+4096)
def _to(cfg):
 I=cfg["batch"]*(cfg["num_kv_heads"]//2)
 if cfg["batch"]in _kA:
  F=_kA[cfg["batch"]]
  assert I*F<=_ad,(cfg,"the split barrier needs every CTA resident")
  return F,True
 N=-(-(cfg["window"]+_a-1)//BK)
 F=1
 for s in range(2,min(_a,N)+1):
  if I<=_nR[s]:
   F=s
 return F,False
@dsl_user_op
def _hw(p:Int32,a:Int64,b:Int64,*,loc=None,ip=None)->Int64:
 return Int64(_r(T.i64(),[_i(p,Int32),_i(a,Int64),_i(b,Int64)],"{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b64 $0, $2, $3, q;\n\t}","=l,r,l,l"))
@dsl_user_op
def _hv(saddr:Int32,*,loc=None,ip=None)->Int64:
 return Int64(_r(T.i64(),[_i(saddr,Int32)],"{\n\t.reg .u64 a;\n\tcvt.u64.u32 a, $1;\n\tcvta.shared.u64 $0, a;\n\t}","=l,r"))
@dsl_user_op
def _v8(addr:Int64,a:Float32,b:Float32,c:Float32,d:Float32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int64),_i(a,Float32),_i(b,Float32),_i(c,Float32),_i(d,Float32)],"st.v4.f32 [$0], {$1, $2, $3, $4};","l,f,f,f,f",side_effects=True)
@dsl_user_op
def _v7(addr:Int64,a:Float32,b:Float32,*,loc=None,ip=None):
 _r(None,[_i(addr,Int64),_i(a,Float32),_i(b,Float32)],"st.v2.f32 [$0], {$1, $2};","l,f,f",side_effects=True)
@dsl_user_op
def _v6(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*2),[_i(addr,Int64)],"ld.relaxed.gpu.v2.f32 {$0, $1}, [$2];","=f,=f,l",side_effects=True)
 return _au(F,Float32,2)
@dsl_user_op
def _np(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.f32()]*4),[_i(addr,Int64)],"ld.relaxed.gpu.v4.f32 {$0, $1, $2, $3}, [$4];","=f,=f,=f,=f,l",side_effects=True)
 return _au(F,Float32,4)
_j3=_gb("release")
_j2=_gb("relaxed")
@dsl_user_op
def _vc(addr:Int64,*,loc=None,ip=None):
 _r(None,[_i(addr,Int64)],"{\n\t.reg .pred p;\n\t.reg .b32 v, i;\n\tmov.b32 i, 0;\n""VO_SPIN:\n\tld.acquire.gpu.global.b32 v, [$0];\n\tsetp.lt.s32 p, v, 0;\n\t@p bra.uni VO_DONE;\n\t"f"add.s32 i, i, 1;\n\tsetp.lt.s32 p, i, {_ms};\n\t@p bra.uni VO_SPIN;\n\ttrap;\n""VO_DONE:\n\t}","l",side_effects=True)
@cute.jit
def _nr(w,sn:Float32,cs:Float32,c:Int32):
 x=[]
 for i in cutlass.range_constexpr(4):
  V,Q=_bc(w[i])
  x+=[V,Q]
 I=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  I=I+_f(I,Int32(4>>m))
 r=_bf(_no(I*Float32(1.0/BK),Float32(_at)))
 n=[_ea(v,r)for v in x]
 y=[]
 for j in cutlass.range_constexpr(4):
  s=_Z(sn,c*4+j)
  N=_Z(cs,c*4+j)
  e,o=n[2*j],n[2*j+1]
  y+=[_sE(_ea(e,N),_ea(o,s)),_no(_ea(e,s),_ea(o,N))]
 return x,y
@cute.jit
def _xW(w,pos:Int64,loc:Int64,mK:cute.Tensor,mV:cute.Tensor,ks:Float32,vs:Float32,inv_freq:Float32,lane:Int32,store:Int32,HKV:cutlass.Constexpr):
 sn,Y=_dq(_ea(_cQ(pos),inv_freq))
 x,y=_nr(w,sn,Y,lane&7)
 F=lane<16
 V=Float32(cutlass.select_(F,ks,vs))
 rs=_bm(V)
 q=[_b_(Float32(cutlass.select_(F,y[i],x[i])),V,rs)for i in range(8)]
 Q=_O(q[0],q[1],q[2],q[3])
 O=_O(q[4],q[5],q[6],q[7])
 Z=mK.iterator.toint()
 N=mV.iterator.toint()+Int64(Int32(F))*(Z-mV.iterator.toint())
 if store!=0:
  _al(N+loc*(HKV*BK)+Int64((lane&15)*8),Q,O)
 return Q,O
@cute.jit
def _uz(mQKV:cute.Tensor,mPos:cute.Tensor,b:Int32,kvh:Int32,tw:Int32,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,NP:cutlass.Constexpr):
 F=(2*HQ+2*HKV)*BK
 O,N=[],[]
 for u in cutlass.range_constexpr(_cZ*BK//8//(128*NP)):
  i=u*(128*NP)+tw
  r=i>>3
  I=b*_a+(r>>3)
  O.append(_dV(mQKV.iterator.toint()+(Int64(I)*F+(kvh*_a+(r&7))*BK+8*(i&7))*2))
  N.append(_cr(mPos.iterator.toint()+Int64(I)*8))
 return O,N
@cute.jit
def _xX(ws,ps,qbase:Int32,inv_freq:Float32,tw:Int32,NP:cutlass.Constexpr):
 for u in cutlass.range_constexpr(_cZ*BK//8//(128*NP)):
  i=u*(128*NP)+tw
  r=i>>3
  I=i&7
  O,N=_dq(_ea(_cQ(ps[u]),inv_freq))
  _,y=_nr(ws[u],O,N,I)
  _dv(qbase+r*BK+(((I>>1)^((r>>1)&3))<<4)+(I&1)*8,_a8(_aQ(y[0],y[1]),_aQ(y[2],y[3])),_a8(_aQ(y[4],y[5]),_aQ(y[6],y[7])))
@cute.jit
def _vb(mQKV:cute.Tensor,gate:Int32,b:Int32,split:Int32,tw:Int32,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 I=_cv(SPLITS)
 N=(2*HQ+2*HKV)*BK
 O=256*_dH(SPLITS)
 for k in cutlass.range_constexpr(-(-I*8//O)):
  c=k*O+tw
  Q=c>>3
  F=split*I+Q
  if(Int32(Q<I)&Int32(F<_hc))!=0:
   V=(Int64(b*_a+F//HQ)*N+(HQ+2*HKV)*BK+(F%HQ)*BK+(c&7)*8)*2
   _aZ(gate+c*16,mQKV.iterator.toint()+V,Int32(16))
@cute.jit
def _AR(acc_O:cute.Tensor,mrun:cute.Tensor,stage:Int32,mls:Int32,gO:Int64,gML:Int64,split:Int32,h:Int32,w:Int32,g:Int32,t:Int32,SPLITS:cutlass.Constexpr,GLOBAL:cutlass.Constexpr):
 I=_cv(SPLITS)
 for F in cutlass.range_constexpr(2):
  ae=(2*w+F)*16+8*h+g
  o=ae//I
  V=split*I+ae-o*I
  if const_expr(GLOBAL):
   Z=Int64(o*(SPLITS*I)+V)
   Q=Int32(o==split)
   O=_hw(Q,_hv(stage+V*(BK*4)+t*16),gO+Z*(BK*4)+t*16)
   for N in cutlass.range_constexpr(4):
    e=2*F+8*N
    _v8(O+N*64,acc_O[e],acc_O[e+4],acc_O[e+1],acc_O[e+5])
   if t==0:
    _v7(_hw(Q,_hv(mls+V*8),gML+Z*8),mrun[F],acc_O[2*F+32])
  else:
   O=_cA(stage+V*(BK*4)+t*16,o)
   for N in cutlass.range_constexpr(4):
    e=2*F+8*N
    _jj(O+N*64,acc_O[e],acc_O[e+4],acc_O[e+1],acc_O[e+5])
   if t==0:
    _ji(_cA(mls+V*8,o),mrun[F],acc_O[2*F+32])
def _nq(tw:Int32,pss:int,SPLITS:int):
 return(tw>>5)*4+pss*32*_dH(SPLITS)<_cv(SPLITS)
@cute.jit
def _tn(sg:cute.Tensor,gate:Int32,tw:Int32,SPLITS:cutlass.Constexpr):
 Q=_cv(SPLITS)
 O=32*_dH(SPLITS)
 V=tw&7
 for F in cutlass.range_constexpr(-(-Q//O)):
  if _nq(tw,F,SPLITS):
   Y=cutlass.min(F*O+(tw>>3),Q-1)
   I=_ey(gate+Y*(BK*2)+V*8)
   N=_ey(gate+Y*(BK*2)+64+V*8)
   Z=list(_t(I[0]))+list(_t(I[1]))+list(_t(N[0]))+list(_t(N[1]))
   for i in cutlass.range_constexpr(8):
    sg[F*8+i]=_bG(Z[i])
@cute.jit
def _Ac(stage:Int32,mls:Int32,gO:Int64,gML:Int64,sg:cute.Tensor,mOut:cute.Tensor,vs:Float32,b:Int32,split:Int32,ns:Int32,tw:Int32,SPLITS:cutlass.Constexpr,GLOBAL:cutlass.Constexpr):
 O=_cv(SPLITS)
 aq=Int64(split*(SPLITS*O))
 aC=tw>>3
 dg=tw&7
 F=Float32(_j0)
 Q=Float32(0.0)
 au=32*_dH(SPLITS)
 for ak in cutlass.range_constexpr(-(-O//au)):
  if _nq(tw,ak,SPLITS):
   rl=ak*au+aC
   aw=split*O+rl
   ay=Int32(rl<O)&Int32(aw<_hc)
   rl=cutlass.min(rl,O-1)
   N,aj=[],[]
   for I in cutlass.range_constexpr(SPLITS):
    rs=I*O+rl
    if const_expr(GLOBAL):
     ah=Int32(I==split)
     N.append(list(_v6(_hw(ah,_hv(mls+rs*8),gML+(aq+rs)*8))))
     ga=_hw(ah,_hv(stage+rs*(BK*4)+dg*16),gO+(aq+rs)*(BK*4)+dg*16)
     aj.append(list(_np(ga))+list(_np(ga+128)))
    else:
     N.append(list(_ln(mls+rs*8)))
     oa=stage+rs*(BK*4)+dg*16
     aj.append(list(_bz(oa))+list(_bz(oa+128)))
   ms=[Float32(cutlass.select_(ns>I,N[I][0],F))for I in range(SPLITS)]
   mx=ms[0]
   for I in cutlass.range_constexpr(1,SPLITS):
    mx=cute.arch.fmax(mx,ms[I])
   Y=cute.make_rmem_tensor((8,),Float32)
   for i in cutlass.range_constexpr(8):
    Y[i]=Q
   V=Q
   for I in cutlass.range_constexpr(SPLITS):
    ok=ms[I]>F
    wk=_ay(cute.arch.fmax(ms[I]-mx,F))
    V=V+wk*Float32(cutlass.select_(ok,N[I][1],Q))
    for i in cutlass.range_constexpr(8):
     Y[i]=Y[i]+wk*Float32(cutlass.select_(ok,aj[I][i],Q))
   aD=vs*_dK(V)
   o=[_a9(Y[i]*aD)for i in range(8)]
   ss=o[0]*o[0]
   for i in cutlass.range_constexpr(1,8):
    ss=cute.math.fma(o[i],o[i],ss)
   for aG in(4,2,1):
    ss=ss+_f(ss,Int32(aG))
   aA=_bf(cute.math.fma(ss,1.0/BK,_at))
   y=[(o[i]*aA)*sg[ak*8+i]for i in range(8)]
   if ay!=0:
    ap=mOut.iterator.toint()+((Int64(b)*_hc+aw)*BK+4*dg)*2
    _al(ap,_v(y[0],y[1]),_v(y[2],y[3]))
    _al(ap+64,_v(y[4],y[5]),_v(y[6],y[7]))
@cute.jit
def _o0(ring:Int32,pt_row:Int64,tile:Int32,c0:Int32,c1:Int32,tid:Int32,P:cutlass.Constexpr):
 if tid<BK:
  F=c0+tile*BK+tid
  N=Int32(F<c1)
  I=F
  _dN(ring+((tile&(_ds.RB-1))*BK+tid)*4,pt_row+Int64(I*N)*4,N*4)
@cute.jit
def _uy(kbase:Int32,vbase:Int32,r0:Int32,r1:Int32,r2:Int32,r3:Int32,kc:Int64,vc:Int64,tile:Int32,c0:Int32,cend:Int32,tid:Int32,pair:Int32,HKV:cutlass.Constexpr):
 V=tid&7
 F=tid>>3
 C=_ds
 I=(tile%C.NS)*(BK*_c)+F*_c+((V^(F&7))<<4)
 Q=[r0,r1,r2,r3]
 for u in cutlass.range_constexpr(BK//16):
  kk=F+16*u
  Y=c0+tile*BK+kk
  O=Int32(Y<cend)
  N=Int64(Q[u]*O)*(HKV*BK)+pair*_c+V*16
  _aZ(kbase+I+u*16*_c,kc+N,O*16)
  _aZ(vbase+I+u*16*_c,vc+N,O*16)
@cute.jit
def _y0(kbase:Int32,vbase:Int32,ring:Int32,kc:Int64,vc:Int64,tile:Int32,c0:Int32,cend:Int32,tid:Int32,pair:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr):
 Z=tid&7
 F=tid>>3
 C=_ds
 I=(tile%C.NS)*(BK*_c)+F*_c+((Z^(F&7))<<4)
 V=ring+(tile&(C.RB-1))*(BK*4)
 Q=[_n(V+(F+16*u)*4)for u in range(BK//16)]
 for u in cutlass.range_constexpr(BK//16):
  kk=F+16*u
  ae=c0+tile*BK+kk
  ag=Q[u]
  O=Int32(ae<cend)
  N=Int64(ag*O)*(HKV*BK)+pair*_c+Z*16
  _aZ(kbase+I+u*16*_c,kc+N,O*16)
  _aZ(vbase+I+u*16*_c,vc+N,O*16)
@cute.jit
def _wS(mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,ring:Int32,kbase:Int32,vbase:Int32,full:Int32,empty:Int32,tid:Int32,b:Int32,pair:Int32,split:Int32,n:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr,SPLITS:cutlass.Constexpr,GLOBAL:cutlass.Constexpr):
 C=_ds
 ah,_,V,Z,F,_=_iU(n,split,WINDOW,SPLITS)
 Y=cutlass.min(Z,ah)
 I=mPT.iterator.toint()+Int64(b)*Int64(mPT.shape[1])*4
 kc=mK.iterator.toint()
 vc=mV.iterator.toint()
 assert BK//16==4 and C.LA<=C.NS
 Q=[]
 for i in cutlass.range_constexpr(C.LA):
  for u in cutlass.range_constexpr(4):
   ae=V+i*BK+(tid>>3)+16*u
   Q.append(_cH(I+Int64(ae)*4,Int32(ae<Z),Int32(0)))
 for i in cutlass.range_constexpr(C.LA):
  if i<F:
   if i+C.LA<F:
    _o0(ring,I,Int32(i+C.LA),V,Z,tid,P)
   _uy(kbase,vbase,Q[4*i],Q[4*i+1],Q[4*i+2],Q[4*i+3],kc,vc,Int32(i),V,Y,tid,pair,HKV)
   _Y(full+i*8)
 for i in cutlass.range(C.LA,F,unroll=1):
  if i+C.LA<F:
   _o0(ring,I,i+C.LA,V,Z,tid,P)
  if i>=C.LA:
   _h(full+((i-C.LA)%C.NS)*8,((i-C.LA)//C.NS)&1)
  if i>=C.NS:
   _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
  _y0(kbase,vbase,ring,kc,vc,i,V,Y,tid,pair,HKV,P)
  _Y(full+(i%C.NS)*8)
 if const_expr(GLOBAL):
  _a4()
 else:
  _ch()
  _dG()
@cute.jit
def _Ad(tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,acc_S:cute.Tensor,acc_O:cute.Tensor,mrun:cute.Tensor,alpha:cute.Tensor,tSrQ:cute.Tensor,tSrK:cute.Tensor,tOrP:cute.Tensor,tOrVt:cute.Tensor,kbase:Int32,vbase:Int32,vtbase:Int32,full:Int32,empty:Int32,h:Int32,p:Int32,w:Int32,lane:Int32,t:Int32,seq:Int32,c0:Int32,c1:Int32,own:Int32,c:Float32,jj:Int32,lo:Int32,hi:Int32,WINDOW:cutlass.Constexpr,NP:cutlass.Constexpr):
 Q=_ds.NS
 F=BK*_c
 Z=_b*(NP*h+p)
 N=vtbase+Z*(_I*BK)
 V=Int32(_e)+2*h+p
 s=p%Q
 I=c0+p*BK
 if const_expr(NP==1):
  if h==1:
   _db(Int32(_b4),Int32(256))
 _h(full+s*8,(p//Q)&1)
 if I+BK>seq:
  _iT(kbase+s*F,vbase+s*F,I,seq,c1,jj,lane,lo,hi,p)
 _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
 _ba(vbase+s*F,N,h,w,lane)
 _j()
 warpgroup.wait_group(0)
 if lane==0:
  _J(empty+s*8)
 if _cn(I,seq,c1,WINDOW)!=0:
  _e6(acc_S,I,t,w,seq,c1,WINDOW)
 if const_expr(NP==1):
  _M(Int32(_b4)+h,Int32(256))
 _bt(acc_S,mrun,alpha,c)
 if const_expr(NP==1):
  if(Int32(h==0)|Int32(own>1))!=0:
   _db(Int32(_b4+1)-h,Int32(256))
 _M(V,Int32(128))
 _bn(acc_S,tOrP)
 for k in cutlass.range(1,own,unroll=1):
  Y=p+NP*k
  s=Y%Q
  I=c0+Y*BK
  _h(full+s*8,(Y//Q)&1)
  if I+BK>seq:
   _iT(kbase+s*F,vbase+s*F,I,seq,c1,jj,lane,lo,hi,p)
  _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
  _ba(vbase+s*F,N+(k&1)*(_I*BK),h,w,lane)
  _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,Z+((k-1)&1))
  warpgroup.wait_group(1)
  if lane==0:
   _J(empty+s*8)
  if _cn(I,seq,c1,WINDOW)!=0:
   _e6(acc_S,I,t,w,seq,c1,WINDOW)
  if const_expr(NP==1):
   _M(Int32(_b4)+h,Int32(256))
  _bt(acc_S,mrun,alpha,c)
  if const_expr(NP==1):
   if(Int32(h==0)|Int32(k<own-1))!=0:
    _db(Int32(_b4+1)-h,Int32(256))
  warpgroup.wait_group(0)
  _j()
  _M(V,Int32(128))
  if _aC(cutlass.min(alpha[0],alpha[1]))!=0:
   _cP(acc_O,alpha)
  _bn(acc_S,tOrP)
 _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,Z+((own-1)&1))
 warpgroup.wait_group(0)
@cute.jit
def _wQ(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mOut:cute.Tensor,scale_log2:Float32,theta:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK:cute.Tensor,sVt:cute.Tensor,sQ:cute.Tensor,kbase:Int32,vbase:Int32,vtbase:Int32,full:Int32,empty:Int32,stage:Int32,mls:Int32,gate:Int32,mCtr:cute.Tensor,mPart:cute.Tensor,tid:Int32,cw:Int32,b:Int32,pair:Int32,split:Int32,n:Int32,WINDOW:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,GLOBAL:cutlass.Constexpr):
 NP=_dH(SPLITS)
 h=cw&1
 p=cw>>1
 ct=tid-128
 tw=ct&127
 w=tw>>5
 O=tw&31
 t=O&3
 aL=pair*2+h
 jj=4*h+w
 tq=p*128+tw
 ws,ps=_uz(mQKV,mPos,b,aL,tq,HQ,HKV,NP)
 nw,aB,aA=_jh(mQKV,mPos,mLoc,b*_a+jj,O,HQ,HKV)
 _vb(mQKV,gate,b,split,ct,HQ,HKV,SPLITS)
 ks=_aB(mKs.iterator.toint())
 vs=_aB(mVs.iterator.toint())
 c=scale_log2*ks
 Q=_bm(cute.math.pow(theta,Float32(2*O)*Float32(1.0/BK)))
 am,_,c0,c1,Y,ns=_iU(n,split,WINDOW,SPLITS)
 ax=(Y-p+NP-1)//NP
 I=tiled_mma_qk.get_slice(tw)
 F=tiled_mma_pv.get_slice(tw)
 aE=I.make_fragment_B(I.partition_B(sK))
 aF=I.make_fragment_A(I.partition_A(sQ))
 au=F.make_fragment_B(F.partition_B(sVt))
 aD=F.make_fragment_A(F.partition_shape_A((_cZ,BK)))
 an=cute.make_rmem_tensor(I.partition_shape_C((_cZ,BK)),Float32)
 N=cute.make_rmem_tensor(F.partition_shape_C((_cZ,_I)),Float32)
 V=cute.make_rmem_tensor((2,),Float32)
 ap=cute.make_rmem_tensor((2,),Float32)
 ag=Int32(_b)+h
 _xX(ws,ps,sQ.iterator.toint()+h*(_cZ*BK),Q,tq,NP)
 _j()
 lo=Int32(0)
 hi=Int32(0)
 if(Int32(c0<=am+jj)&Int32(am+jj<c1))!=0:
  lo,hi=_xW(nw,aB,aA,mK,mV,ks,vs,Q,O,Int32(p==0),HKV)
 _M(ag,Int32(128*NP))
 for i in cutlass.range_constexpr(cute.size(N)):
  N[i]=Float32(0.0)
 for v1 in cutlass.range_constexpr(2):
  V[v1]=Float32(_j0)
 if ax>0:
  _Ad(tiled_mma_qk,tiled_mma_pv,an,N,V,ap,aF,aE,aD,au,kbase,vbase,vtbase,full,empty,h,p,w,O,t,am,c0,c1,ax,c,jj,lo,hi,WINDOW,NP)
 if const_expr(NP==2):
  if Y>0:
   ay=vtbase+h*(2*_b*_I*BK)
   _M(ag,Int32(256))
   if p==1:
    _sG(N,V,ay,tw)
   _M(ag,Int32(256))
   if p==0:
    _qX(N,V,ay,tw)
 Z=SPLITS*SPLITS*_cv(SPLITS)
 gO=mPart.iterator.toint()+Int64(b)*(Z*BK*4)
 aw=mPart.iterator.toint()+Int64(mOut.shape[0])*(Z*BK*4)+Int64(b)*(Z*8)
 al=mCtr.iterator.toint()+Int64(b)*4
 ak=Int32(1)
 if split==0:
  ak=Int32(0x7FFFFFFF-(SPLITS-2))
 if const_expr(not GLOBAL):
  _ch()
 if(Int32(Y>0)&Int32(p==0))!=0:
  _AR(N,V,stage,mls,gO,aw,split,h,w,O>>2,t,SPLITS,GLOBAL)
 _a4()
 if const_expr(not GLOBAL):
  _dG()
 _M(Int32(_iG),Int32(256*NP))
 if const_expr(GLOBAL):
  if ct==0:
   _j3(al,ak)
 sg=cute.make_rmem_tensor((8*-(-_cv(SPLITS)//(32*NP)),),Float32)
 _tn(sg,gate,ct,SPLITS)
 if const_expr(GLOBAL):
  if ct==0:
   _vc(al)
   _j2(al,ak)
  _M(Int32(_iG),Int32(256*NP))
 else:
  _ch()
 _Ac(stage,mls,gO,aw,sg,mOut,vs,b,split,ns,ct,SPLITS,GLOBAL)
@cute.kernel
def _y1(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mOut:cute.Tensor,mCtr:cute.Tensor,mPart:cute.Tensor,scale_log2:Float32,theta:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK_layout:cute.ComposedLayout,sVt_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,GLOBAL:cutlass.Constexpr):
 _H()
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 NP=_dH(SPLITS)
 C=_j1[NP]
 ak=_cv(SPLITS)
 I,_,_=cute.arch.thread_idx()
 ae,b,aj=cute.arch.block_idx()
 F=cutlass.memory.SmemAllocator()
 O=F.allocate_array(Uint8,num_elems=C.NS*BK*_c,byte_alignment=1024)
 ag=F.allocate_array(Uint8,num_elems=C.NS*BK*_c,byte_alignment=1024)
 Q=F.allocate_array(Uint8,num_elems=2*NP*_b*_I*BK,byte_alignment=1024)
 am=F.allocate_array(Uint8,num_elems=2*_cZ*BK,byte_alignment=1024)
 au=F.allocate_array(Int32,num_elems=C.RB*BK,byte_alignment=16).toint()
 ah=F.allocate_array(cutlass.Int64,num_elems=2*C.NS,byte_alignment=8).toint()
 an=F.allocate_array(Float32,num_elems=SPLITS*ak*BK,byte_alignment=16).toint()
 aw=F.allocate_array(Float32,num_elems=SPLITS*ak*2,byte_alignment=16).toint()
 aq=F.allocate_array(Uint8,num_elems=ak*BK*2,byte_alignment=16).toint()
 n=_aw(mLen.iterator.toint()+Int64(b)*4)
 Y=ah
 N=ah+C.NS*8
 V=Q.toint()
 if I==0:
  for s in cutlass.range_constexpr(C.NS):
   _L(Y+s*8,Int32(128))
   _L(N+s*8,Int32(8))
  _bI()
 if I<128:
  Z=8*BK//16
  for k in cutlass.range_constexpr(-(-2*NP*_b*Z//128)):
   i=k*128+I
   if i<2*NP*_b*Z:
    _dP(V+(i//Z)*(_I*BK)+64*BK+(i%Z)*16,Int32(_e5))
  _j()
 cute.arch.sync_threads()
 if const_expr(not GLOBAL):
  _fy()
 sK=cute.make_tensor(cute.recast_ptr(O,sK_layout.inner,dtype=_u),sK_layout.outer)
 ax=cute.make_tensor(cute.recast_ptr(Q,sVt_layout.inner,dtype=_u),sVt_layout.outer)
 sQ=cute.make_tensor(cute.recast_ptr(am,sQ_layout.inner,dtype=_u),sQ_layout.outer)
 wg=cute.arch.make_warp_uniform(I//128)
 if wg==0:
  cute.arch.setmaxregister_decrease(C.PREG)
  _wS(mK,mV,mPT,au,O.toint(),ag.toint(),Y,N,I,b,aj,ae,n,HKV,P,WINDOW,SPLITS,GLOBAL)
 else:
  cute.arch.setmaxregister_increase(C.CREG)
  _wQ(mQKV,mPos,mLoc,mKs,mVs,mK,mV,mOut,scale_log2,theta,tiled_mma_qk,tiled_mma_pv,sK,ax,sQ,O.toint(),ag.toint(),V,Y,N,an,aw,aq,mCtr,mPart,I,wg-1,b,aj,ae,n,WINDOW,HQ,HKV,SPLITS,GLOBAL)
@cute.jit
def _y2(mQKV:cute.Tensor,mPos:cute.Tensor,mLoc:cute.Tensor,mLen:cute.Tensor,mPT:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mOut:cute.Tensor,mCtr:cute.Tensor,mPart:cute.Tensor,scale_log2:Float32,theta:Float32,stream,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,GLOBAL:cutlass.Constexpr):
 C=_ds
 K=cute.nvgpu.OperandMajorMode.K
 ae=warpgroup.OperandSource.RMEM
 I=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_cZ,BK))
 F=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_cZ,_I),a_source=ae)
 N=warpgroup.SmemLayoutAtomKind
 Q=cute.tile_to_shape(warpgroup.make_smem_layout_atom(N.K_SW128,_u),(BK,_c,C.NS),(0,1,2))
 Z=N.K_SW64
 O=cute.tile_to_shape(warpgroup.make_smem_layout_atom(Z,_u),(_I,BK,2*_dH(SPLITS)*_b),(0,1,2))
 V=cute.tile_to_shape(warpgroup.make_smem_layout_atom(N.K_SW64,_u),(_cZ,BK,2),(0,1,2))
 Y={}if const_expr(GLOBAL)else{"cluster":(SPLITS,1,1)}
 _y1(mQKV,mPos,mLoc,mLen,mPT,mKs,mVs,mK,mV,mOut,mCtr,mPart,scale_log2,theta,I,F,Q,O,V,WINDOW,P,HQ,HKV,SPLITS,GLOBAL).launch(use_pdl=True,grid=(SPLITS,mLen.shape[0],HKV//2),block=(_g4(_dH(SPLITS)),1,1),smem=_mt(SPLITS),stream=stream,min_blocks_per_mp=C.OCC,preferred_smem_carveout=100,**Y)
def _BJ(WINDOW,P,HQ,HKV,SPLITS,GLOBAL):
 N=(WINDOW,P,HQ,HKV,SPLITS,GLOBAL)
 Y=_jg.get(N)
 if Y is None:
  assert WINDOW>0 and HQ==_a*HKV and HKV==2 and 1<=SPLITS<=_a,N
  assert _cv(SPLITS)<=4*32 and _mt(SPLITS)+1024<=228*1024,N
  D=BK
  F,V,I,O=cute.sym_int(),cute.sym_int(),cute.sym_int(),cute.sym_int()
  ag,Z=cute.sym_int(),cute.sym_int()
  Q=(2*HQ+2*HKV)*D
  Y=cute.compile(_y2,_z(cutlass.BFloat16,(F,Q),(Q,1)),_z(Int64,(F,),(1,)),_z(Int64,(F,),(1,)),_z(Int32,(I,),(1,)),_z(Int32,(I,O),(O,1)),_z(Float32,(1,),(1,)),_z(Float32,(1,),(1,)),_z(Uint8,(V,HKV*D),(HKV*D,1)),_z(Uint8,(V,HKV*D),(HKV*D,1)),_z(cutlass.BFloat16,(I,_a,HQ*D),(_a*HQ*D,HQ*D,1)),_z(Int32,(ag,),(1,)),_z(Float32,(Z,),(1,)),Float32(0.0),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),WINDOW,P,HQ,HKV,SPLITS,GLOBAL,options="--enable-tvm-ffi")
  _jg[N]=Y
 return Y
_qV=math.log2(math.e)
def _AQ(data,splits,glob):
 F=data["config"]["batch"]*splits*splits*_cv(splits)if glob else 0
 return torch.empty((max(F,1)*(BK+2),),dtype=torch.float32,device=data["qkv"].device)
def _AS(data,fn,out,part):
 F=data["config"]
 I,d=F["num_kv_heads"],F["head_dim"]
 fn(data["qkv"].contiguous().view(F["batch"]*_a,-1),data["positions"],data["cache_loc"],data["cache_seqlens"],data["page_table"],data["k_scale"].view(1),data["v_scale"].view(1),data["k_cache"].view(torch.uint8).view(-1,I*d),data["v_cache"].view(torch.uint8).view(-1,I*d),out,_nS(),part,F["sm_scale"]*F["qk_scale_factor"]*_qV,float(F["rope_theta"]))
 return out
def _wR(window,cfg):
 I,F,_=_ab
 confs=[_to(dict(cfg,batch=b))for b in range(1,cfg["batch"]+1)]
 fns=[_BJ(window,1,I,F,splits,glob)for splits,glob in confs]
 def plan(data):
  if not _pV(data,window):
   return _bk(data)
  i=min(data["config"]["batch"],len(fns))-1
  F,I=confs[i]
  assert not I or data["config"]["batch"]*F<=_ad,"the split barrier needs every CTA resident"
  return _AS(data,fns[i],_tV(data),_AQ(data,F,I))
 return plan
def _CA(L,window,cfg,width):
 assert L==8 and window,("verify_onestep serves sliding verify blocks",L,window)
 return _wR(window,cfg)
_rm=(8,2048,32,86008)
def _Cz():
 I,F,N,O=_rm
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _CA(I,F,Q,O)
from cutlass import BFloat16,Float32,Int32,Int64,const_expr,Float16,Uint8
_qn=BK//_a
_mN=_aE("mul")
_mM=_aE("add")
_cw=BK*_c
_mJ={1:3,8:2}
_hP=228*1024
_hh=float("-inf")
_i7={}
_n7=2*20*32*4
def _uT(L,WINDOW,CHUNK):
 return _lt(L,WINDOW)*2*_cw+(CHUNK+(BK if WINDOW>0 else 0))*4+128
def _kg():
 return _aq*(2*_cw+BK*4+4)+_n7+256+256
def _pd(L,WINDOW,SPLITS,CHUNK,span):
 if _cR(L,WINDOW,1):
  return True
 return SPLITS*CHUNK>=span or(_gT(L,WINDOW,SPLITS,CHUNK)and span<=WINDOW+L-1)
def _kR(cfg,page_table_width):
 L,Q,V=cfg["q_len"],cfg["window"],cfg["page_size"]
 N,O=cfg["batch"],cfg["num_kv_heads"]//2
 F=_ad*_aq
 I=min(F,max(2,-(-int(_lb*F)//N)+2))
 return I,_b*BK,(F,1,1)
@dsl_user_op
def _Ar(x:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(T.i32(),[_i(x,Int32)],"movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;","=r,r",side_effects=True))
@cute.jit
def _qk(ks:Int32,vs:Int32,key_off:Int32,kabs:Int32,qa:cute.Tensor,o:cute.Tensor,ol:cute.Tensor,mrun:cute.Tensor,sl2:Float32,lane:Int32,h:Int32,seq:Int32,c1:Int32):
 g=lane>>2
 t=lane&3
 t2=2*t
 N=cute.make_rmem_tensor((8,),Float32)
 ah=ks+(key_off+(lane&7))*_c+(((h*4+(lane>>3))^(lane&7))<<4)
 for F in cutlass.range_constexpr(2):
  k0=_m8(ah+(2*F)*8*_c)
  k1=_m8(ah+(2*F+1)*8*_c)
  c=[Float32(0.0)]*4
  for m in cutlass.range_constexpr(4):
   aB,ay=_bE(k0[m])
   aC,az=_bE(k1[m])
   c=_bh([aB,aC,ay,az],qa[m*4],qa[m*4+2],c)
  for e in cutlass.range_constexpr(4):
   N[F*4+e]=c[e]
 aq=Int32(kabs+32>cutlass.min(c1,seq+1))
 for _ in cutlass.range(_o9(aq),unroll=1):
  hi=cutlass.min(c1-1,seq)
  for F in cutlass.range_constexpr(2):
   for e in cutlass.range_constexpr(4):
    aA=kabs+16*F+8*(e>>1)+g
    N[F*4+e]=_bj(Int32(aA<=hi),N[F*4+e])
 I=[]
 nm=[]
 Q=Float32(1.0)
 for c in cutlass.range_constexpr(2):
  mx=_N(_N(N[c],N[2+c]),_N(N[4+c],N[6+c]))
  for x in(4,8,16):
   mx=_N(mx,_f(mx,Int32(x)))
  Y=mrun[c]
  V=_N(Y,mx*sl2)
  Z=_W(V)
  an=_ay(Y-Z)
  mrun[c]=V
  I.append(an)
  Q=_ie(Q,an)
  nm.append(Float32(0.0)-Z)
 pb=[]
 for F in cutlass.range_constexpr(2):
  pb.append([_Ar(_bY(N[F*4+2*r],N[F*4+2*r+1],sl2,nm[0],nm[1]))for r in range(2)])
 if _aC(Q)!=0:
  for c in cutlass.range_constexpr(2):
   ol[c]=ol[c]*I[c]
   for j in cutlass.range_constexpr(4):
    for r in cutlass.range_constexpr(2):
     o[4*j+2*r+c]=o[4*j+2*r+c]*I[c]
 for F in cutlass.range_constexpr(2):
  d=_bh([Int32(_eG)]*4,pb[F][0],pb[F][1],[ol[0],ol[1],ol[0],ol[1]])
  ol[0]=d[0]
  ol[1]=d[1]
  aw=vs+(key_off+16*F+t2)*_c+(g&3)*4
  for dg in cutlass.range_constexpr(2):
   ak=h*4+dg*2+(g>>2)
   w=[]
   for q in cutlass.range_constexpr(4):
    dk=(q&1)+8*(q>>1)
    w.append(_n(aw+dk*_c+((ak^(t2+(q&1)))<<4)))
   t0=_a7(w[0],w[1],0x5140)
   t1=_a7(w[0],w[1],0x7362)
   t3=_a7(w[2],w[3],0x5140)
   t4=_a7(w[2],w[3],0x7362)
   x=[_a7(t0,t3,0x5410),_a7(t0,t3,0x7632),_a7(t1,t4,0x5410),_a7(t1,t4,0x7632)]
   v=[_bE(x[e])for e in range(4)]
   for ep in cutlass.range_constexpr(2):
    j=dg*2+ep
    d=_bh([v[ep][0],v[ep+2][0],v[ep][1],v[ep+2][1]],pb[F][0],pb[F][1],[o[4*j],o[4*j+1],o[4*j+2],o[4*j+3]])
    for e in cutlass.range_constexpr(4):
     o[4*j+e]=d[e]
@cute.jit
def _ql(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,o:cute.Tensor,mrun:cute.Tensor,ol:cute.Tensor,row0:Int32,lane:Int32):
 g=lane>>2
 t=lane&3
 for c in cutlass.range_constexpr(2):
  I=row0+2*t+c
  for F in cutlass.range_constexpr(2):
   O=mO.iterator.toint()+Int64(I)*(BK*4)+((F*2+(g>>2))*16+(g&3)*4)*4
   _bx(O,o[4*(2*F)+c],o[4*(2*F+1)+c],o[4*(2*F)+2+c],o[4*(2*F+1)+2+c])
  if g==0:
   _f8(mM,mL,I,mrun[c],ol[c])
@cute.jit
def _mK(o:cute.Tensor,mrun:cute.Tensor,ol:cute.Tensor,xo:Int32):
 for k in cutlass.range_constexpr(16):
  _ax(xo+k*128,o[k])
 for c in cutlass.range_constexpr(2):
  _ax(xo+(16+c)*128,mrun[c])
  _ax(xo+(18+c)*128,ol[c])
@cute.jit
def _mL(o:cute.Tensor,mrun:cute.Tensor,ol:cute.Tensor,xo:Int32):
 for c in cutlass.range_constexpr(2):
  V=_aa(xo+(16+c)*128)
  Z=_aa(xo+(18+c)*128)
  F=_N(mrun[c],V)
  I=_W(F)
  O=_ay(mrun[c]-I)
  Q=_ay(V-I)
  for j in cutlass.range_constexpr(4):
   for r in cutlass.range_constexpr(2):
    k=4*j+2*r+c
    o[k]=o[k]*O+_aa(xo+k*128)*Q
  ol[c]=ol[c]*O+Z*Q
  mrun[c]=F
@dsl_user_op
def _vH(addr:Int64,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([T.i32()]*2),[_i(addr,Int64)],"ld.global.nc.v2.b32 {$0, $1}, [$2];","=r,=r,l",side_effects=True)
 return _au(F,Int32,2)
@cute.jit
def _fJ(ld:cute.Tensor,rowt:cute.Tensor,qkv:Int64,width:Int32,b:Int32,kvh:Int32,g:Int32,t:Int32,nrow:Int32,loc:Int64,lane:Int32,HQ:cutlass.Constexpr):
 Q=qkv+(Int64(b)*Int64(width)+Int64((kvh*_a+g)*BK+4*t))*2
 N=[]
 for m in cutlass.range_constexpr(4):
  Y,Z=_vH(Q+32*m)
  N+=[Y,Z]
 F=lane>>4
 V=(lane>>3)&1
 c=lane&7
 w=_gD(qkv+(Int64(b)*Int64(width)+Int64((HQ+2*F+V)*BK+c*_a))*2,nrow)
 O=_cc(loc+Int64(b)*8,nrow)*(2*BK)
 for k in cutlass.range_constexpr(8):
  ld[k]=N[k]
 for k in cutlass.range_constexpr(4):
  ld[8+k]=w[k]
 rowt[0]=O
@cute.jit
def _me(qa:cute.Tensor,ld:cute.Tensor,rowt:cute.Tensor,nrow:Int32,g:Int32,t:Int32,kc:Int64,vc:Int64,kscale:Float32,vscale:Float32,lane:Int32,nr:Int32):
 qw=[ld[k]for k in range(8)]
 w=[ld[8+k]for k in range(4)]
 ah=rowt[0]
 ae=lane>>4
 hh=(lane>>3)&1
 c=lane&7
 x=[]
 for m in cutlass.range_constexpr(4):
  a0,a1=_bc(qw[2*m])
  a2,a3=_bc(qw[2*m+1])
  x.append([a0,a1,a2,a3])
 s=[]
 for m in cutlass.range_constexpr(4):
  p=(x[m][0]*x[m][0]+x[m][1]*x[m][1])+(x[m][2]*x[m][2]+x[m][3]*x[m][3])
  s.append(p+_f(p,Int32(1)))
 v=(s[0]+s[2])+(s[1]+s[3])
 ss=v+_f(v,Int32(2))
 r=_bf(_mM(ss*Float32(1.0/BK),Float32(_at)))
 for m in cutlass.range_constexpr(4):
  n=[_mN(e,r)for e in x[m]]
  qa[m*4]=_aQ(n[0],n[1])
  qa[m*4+2]=_aQ(n[2],n[3])
  qa[m*4+1]=Int32(0)
  qa[m*4+3]=Int32(0)
 if nrow!=0:
  y=[]
  for i in cutlass.range_constexpr(4):
   V,Q=_bc(w[i])
   y+=[V,Q]
  Y=(y[0]*y[0]+y[1]*y[1])+(y[2]*y[2]+y[3]*y[3])+((y[4]*y[4]+y[5]*y[5])+(y[6]*y[6]+y[7]*y[7]))
  for m in cutlass.range_constexpr(3):
   Y=Y+_f(Y,Int32(_qn>>(m+1)))
  rk=_bf(_mM(Y*Float32(1.0/BK),Float32(_at)))
  F=ae!=0
  sc=Float32(cutlass.select_(F,vscale,kscale))
  rs=_bm(sc)
  q=[_b_(Float32(cutlass.select_(F,e,_mN(e,rk))),sc,rs)for e in y]
  V=_O(q[0],q[1],q[2],q[3])
  Q=_O(q[4],q[5],q[6],q[7])
  _al(cutlass.select_(F,vc,kc)+ah+Int64(hh*BK+c*_a),V,Q)
  _bO(nr+lane*8,V,Q)
@cute.jit
def _t4(qa:cute.Tensor,qkv:Int64,width:Int32,b:Int32,kvh:Int32,g:Int32,t:Int32,nrow:Int32,loc:Int64,kc:Int64,vc:Int64,kscale:Float32,vscale:Float32,lane:Int32,nr:Int32,HQ:cutlass.Constexpr):
 I=cute.make_rmem_tensor((12,),Int32)
 F=cute.make_rmem_tensor((1,),Int64)
 _fJ(I,F,qkv,width,b,kvh,g,t,nrow,loc,lane,HQ)
 _me(qa,I,F,nrow,g,t,kc,vc,kscale,vscale,lane,nr)
@cute.jit
def _cm(qkv:Int64,width:Int32,bb:Int32,kvh:Int32,loc:Int64,lane:Int32,HQ:cutlass.Constexpr):
 F=qkv+Int64(bb)*Int64(width)*2
 a=F+Int64((kvh*_a+lane)*BK)*2
 a=cutlass.select_(lane>=8,F+Int64((HQ+lane-8)*BK)*2,a)
 a=cutlass.select_(lane==12,loc+Int64(bb)*8,a)
 if lane<13:
  cute.arch.inline_ptx("prefetch.global.L2 [{$r0}];",read_only_args=[a])
@cute.jit
def _vI(st:Int32,kk:Int32,lane:Int32,nr:Int32):
 N,I=_ey(nr+lane*8)
 F=((lane>>3)&1)*4+((lane&7)>>1)
 _bO(st+(lane>>4)*_cw+kk*_c+((F^(kk&7))<<4)+(lane&1)*8,N,I)
@dsl_user_op
def _hQ(*,loc=None,ip=None)->Int64:
 return Int64(_r(T.i64(),[],"createpolicy.fractional.L2::evict_first.b64 $0, 1.0;","=l",side_effects=True))
@cute.jit
def _bH(dst:Int32,src:Int64,size:Int32,pol:Int64):
 cute.arch.inline_ptx("cp.async.cg.shared.global.L2::cache_hint [{$r0}], [{$r1}], 16, {$r2}, {$r3};",read_only_args=[dst,src,size,pol])
@cute.jit
def _nD(st:Int32,pts:Int32,valid:Int32,kc:Int64,vc:Int64,tid:Int32,pol:Int64):
 Q=tid&7
 F=tid>>3
 I=st+F*_c+((Q^(F&7))<<4)
 for i in cutlass.range_constexpr(4):
  V=_n(pts+(F+16*i)*4)
  N=_U(Int32(F+16*i<valid),Int32(16),Int32(0))
  O=Int64(cutlass.max(V,Int32(0)))*(2*BK)+Q*16
  _bH(I+16*i*_c,kc+O,N,pol)
  _bH(I+16*i*_c+_cw,vc+O,N,pol)
@cute.kernel
def _uR(mQKV:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mLoc:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,HQ:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,MAXP:cutlass.Constexpr):
 _H()
 cute.arch.griddepcontrol_wait()
 F=_aq
 ah,_,_=cute.arch.thread_idx()
 c,_,_=cute.arch.block_idx()
 aR,_,_=cute.arch.grid_dim()
 cute.arch.griddepcontrol_launch_dependents()
 am=cutlass.memory.SmemAllocator()
 aG=am.allocate_array(Uint8,num_elems=F*2*_cw,byte_alignment=128).toint()
 az=am.allocate_array(Int32,num_elems=F*BK,byte_alignment=16).toint()
 aA=am.allocate_array(Int32,num_elems=F,byte_alignment=16).toint()
 xs=am.allocate_array(Uint8,num_elems=_n7,byte_alignment=16).toint()
 nr=am.allocate_array(Uint8,num_elems=256,byte_alignment=16).toint()
 an=ah>>5
 I=ah&31
 g=I>>2
 t=I&3
 h=an&1
 aC=an>>1
 nb=mLen.shape[0]
 bh=mLen.iterator.toint()
 aj=Int32(0)
 ae=Int32(0)
 nl=[]
 for p in cutlass.range_constexpr(MAXP):
  nl.append(_dO(bh+Int64(p*32+I)*4,Int32(p*32+I<nb),Int32(0)))
 for p in cutlass.range_constexpr(MAXP):
  tl=(nl[p]+(BK-1))//BK
  s_=tl
  m_=tl
  for k in cutlass.range_constexpr(5):
   s_=s_+_b8(s_,Int32(1<<k))
   m_=cutlass.max(m_,_b8(m_,Int32(1<<k)))
  aj=aj+s_
  ae=cutlass.max(ae,m_)
 w=cutlass.max((aj+aR-1)//aR,Int32(CHUNK//BK))
 w=cutlass.max(w,(ae+(SPLITS-2))//(SPLITS-1))
 Y=c*w
 g1=cutlass.min(Y+w,aj)
 if Y<g1:
  b=Int32(0)
  Z=Int32(0)
  cb=Int32(0)
  for p in cutlass.range_constexpr(MAXP):
   tl=(nl[p]+(BK-1))//BK
   aq=tl
   for k in cutlass.range_constexpr(5):
    up=_d8(aq,Int32(1<<k))
    aq=aq+_U(Int32(I>=(1<<k)),up,Int32(0))
   aE=_bZ(_aL(Int32(cb+aq<=Y)&Int32(p*32+I<nb)))
   au=cb+_K(aq,cutlass.max(aE-1,Int32(0)))
   Z=_U(Int32(aE>0),au,Z)
   b=b+aE
   cb=cb+_K(aq,Int32(31))
  n=Int32(0)
  for p in cutlass.range_constexpr(MAXP):
   n=_U(Int32((b>>5)==p),_K(nl[p],b&31),n)
  ak=_aB(mKs.iterator.toint())
  bD=scale_log2*ak
  aB=mQKV.iterator.toint()
  qw=mQKV.shape[1]
  aw=mPT.shape[1]
  aS=mPT.iterator.toint()
  kc=mK.iterator.toint()
  vc=mV.iterator.toint()
  O=g1-Y
  aP=h
  a8=mLoc.iterator.toint()
  aD=_aB(mVs.iterator.toint())
  aI=Int32(an==0)&Int32(Z+(n+BK-1)//BK<=g1)
  a7=cute.make_rmem_tensor((12,),Int32)
  aJ=cute.make_rmem_tensor((1,),Int64)
  _fJ(a7,aJ,aB,qw,b,aP,g,t,aI,a8,I,HQ)
  a9=_hQ()
  V=b
  Q=Z
  N=n
  for s in cutlass.range_constexpr(F-1):
   if s<O:
    if Y+s>=Q+(N+BK-1)//BK:
     Q=Q+(N+BK-1)//BK
     V=V+1
     N=Int32(0)
     for p in cutlass.range_constexpr(MAXP):
      N=_U(Int32((V>>5)==p),_K(nl[p],V&31),N)
     _cm(aB,qw,V,h,mLoc.iterator.toint(),I,HQ)
    _es(az+s*(BK*4),aA+s*4,aS,aw,V,(Y+s-Q)*BK,N,ah)
  _bi()
  _by(0)
  cute.arch.barrier()
  for s in cutlass.range_constexpr(F-1):
   if s<O:
    _nD(aG+s*(2*_cw),az+s*(BK*4),_n(aA+s*4),kc,vc,ah,a9)
   pe=s+F-1
   if pe<O:
    if Y+pe>=Q+(N+BK-1)//BK:
     Q=Q+(N+BK-1)//BK
     V=V+1
     N=Int32(0)
     for p in cutlass.range_constexpr(MAXP):
      N=_U(Int32((V>>5)==p),_K(nl[p],V&31),N)
     _cm(aB,qw,V,h,mLoc.iterator.toint(),I,HQ)
    _es(az+(pe%F)*(BK*4),aA+(pe%F)*4,aS,aw,V,(Y+pe-Q)*BK,N,ah)
   _bi()
  qa=cute.make_rmem_tensor((16,),Int32)
  _me(qa,a7,aJ,aI,g,t,kc,vc,ak,aD,I,nr)
  o=cute.make_rmem_tensor((16,),Float32)
  ol=cute.make_rmem_tensor((2,),Float32)
  ag=cute.make_rmem_tensor((2,),Float32)
  for k in cutlass.range_constexpr(16):
   o[k]=Float32(0.0)
  for hd in cutlass.range_constexpr(2):
   ol[hd]=Float32(0.0)
   ag[hd]=Float32(_hh)
  tn=(n+BK-1)//BK
  xo=xs+h*(20*32*4)+I*4
  for it in cutlass.range(O,unroll=1):
   _by(F-2)
   cute.arch.barrier()
   ay=it+F-1
   if ay<O:
    _nD(aG+(ay%F)*(2*_cw),az+(ay%F)*(BK*4),_n(aA+(ay%F)*4),kc,vc,ah,a9)
   pe=ay+F-1
   if pe<O:
    if Y+pe>=Q+(N+BK-1)//BK:
     Q=Q+(N+BK-1)//BK
     V=V+1
     N=Int32(0)
     for p in cutlass.range_constexpr(MAXP):
      N=_U(Int32((V>>5)==p),_K(nl[p],V&31),N)
     _cm(aB,qw,V,h,mLoc.iterator.toint(),I,HQ)
    _es(az+(pe%F)*(BK*4),aA+(pe%F)*4,aS,aw,V,(Y+pe-Q)*BK,N,ah)
   _bi()
   ks=aG+(it%F)*(2*_cw)
   kt=(Y+it-Z)*BK
   if Y+it+1==Z+tn:
    if an==0:
     _vI(ks,n-1-kt,I,nr)
    cute.arch.barrier()
   if kt+aC*32<n:
    _qk(ks,ks+_cw,aC*32,kt+aC*32,qa,o,ol,ag,bD,I,h,n-1,n)
   if Y+it+1==cutlass.min(g1,Z+tn):
    a4=c-Z//w
    if aC==1:
     _mK(o,ag,ol,xo)
    cute.arch.barrier()
    if aC==0:
     _mL(o,ag,ol,xo)
     _ql(mO,mM,mL,o,ag,ol,((b*2+aP)*SPLITS+a4)*_a,I)
    if Z+tn<=g1:
     aQ=(Z+tn-1)//w-Z//w
     for i in cutlass.range(ah,(SPLITS-1-aQ)*2*_a,_c,unroll=1):
      e=i>>3
      bC=((b*2+(e&1))*SPLITS+aQ+1+(e>>1))*_a+(i&7)
      _bw(mM.iterator.toint()+Int64(bC)*4,Float32(_hh))
    if Y+it+1<g1:
     Z=Z+tn
     b=b+1
     n=Int32(0)
     for p in cutlass.range_constexpr(MAXP):
      n=_U(Int32((b>>5)==p),_K(nl[p],b&31),n)
     tn=(n+BK-1)//BK
     _t4(qa,aB,qw,b,aP,g,t,Int32(an==0)&Int32(Z+tn<=g1),a8,kc,vc,ak,aD,I,nr,HQ)
     for k in cutlass.range_constexpr(16):
      o[k]=Float32(0.0)
     for hd in cutlass.range_constexpr(2):
      ol[hd]=Float32(0.0)
      ag[hd]=Float32(_hh)
  _by(0)
@cute.jit
def _uS(mQKV:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mLoc:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,stream,HQ:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,MAXP:cutlass.Constexpr):
 _uR(mQKV,mK,mV,mPT,mLen,mKs,mVs,mLoc,mO,mM,mL,scale_log2,HQ,SPLITS,CHUNK,MAXP).launch(use_pdl=True,grid=(_ad*_aq,1,1),block=(_c,1,1),smem=_kg(),stream=stream,min_blocks_per_mp=_aq,preferred_smem_carveout=100)
def _A8(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MAXP):
 I=(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MAXP)
 fn=_i7.get(I)
 if fn is None:
  assert L in(1,8)and HQ==_a*HKV and HKV%2==0 and CHUNK%BK==0,I
  assert not _gT(L,WINDOW,SPLITS,CHUNK)or WINDOW+L-1-SPLITS*CHUNK<=BK,(I,"the last split's remainder overflows its rows")
  aj=_mJ[L]
  assert _cR(L,WINDOW,P)or aj*(_uT(L,WINDOW,CHUNK)+_aY)<=(_hP),(I,"smem breaks the stated occupancy")
  M,D=L*_a,BK
  O,Y,N,V=cute.sym_int(),cute.sym_int(),cute.sym_int(),cute.sym_int()
  Q=(N,HKV,SPLITS,M,D)
  ah=_cR(L,WINDOW,P)
  if ah:
   assert HKV==2 and SPLITS>=2,I
   assert _aq*(_kg()+_aY)<=_hP,I
  F=(2*HQ+2*HKV)*D
  fn=cute.compile(_uS,_z(BFloat16,(O,F),(F,1)),_z(Uint8,(Y,HKV*D),(HKV*D,1)),_z(Uint8,(Y,HKV*D),(HKV*D,1)),_z(Int32,(N,V),(V,1)),_z(Int32,(N,),(1,)),_z(Float32,(),()),_z(Float32,(),()),_z(Int64,(O,),(1,)),_z(Float32,Q,(HKV*SPLITS*M*D,SPLITS*M*D,M*D,D,1)),_z(Float32,Q[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_z(Float32,Q[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),*((HQ,SPLITS,CHUNK,MAXP)),options="--enable-tvm-ffi")
  _i7[I]=fn
 return fn
_oA=float("-inf")
def _pe(SPLITS):
 F=9
 I=1
 while I<32 and I*F<SPLITS:
  I*=2
 K=(SPLITS+I-1)//I
 return I,1,K
@cute.kernel
def _yg(part_o:cute.Tensor,part_m:cute.Tensor,part_l:cute.Tensor,qkv:cute.Tensor,v_scale:cute.Tensor,out:cute.Tensor,SPLITS:cutlass.Constexpr,L:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SL:cutlass.Constexpr,NW:cutlass.Constexpr,E:cutlass.Constexpr):
 _H()
 G=HQ//HKV
 M=L*G
 W=(2*HQ+2*HKV)*BK
 aL=4*NW//SL
 K=(SPLITS+SL-1)//SL
 Z,_,_=cute.arch.thread_idx()
 aF,_,_=cute.arch.block_idx()
 aD=Z>>3
 dg=Z&7
 ag=aD%SL
 au=aF*aL+aD//SL
 hq=au%HQ
 t=au//HQ
 b=t//L
 r=(t%L)*G+hq%G
 aN=hq//G
 ak=_g(qkv)+(Int64(t)*W+(HQ+2*HKV)*BK+hq*BK+4*dg)*2
 aB=_bX(ak)
 aC=_bX(ak+64)
 vs=_d7(_g(v_scale))
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 ap=((b*HKV+aN)*SPLITS+ag)*M+r
 an=_g(part_m)+Int64(ap)*4
 al=_g(part_l)+Int64(ap)*4
 F=_g(part_o)+(Int64(ap)*BK+4*dg)*4
 N=Float32(_oA)
 ms,ls,os,Y=[],[],[],[]
 for k in cutlass.range_constexpr(K):
  aT=const_expr((k+1)*SL<=SPLITS)
  aI=ag+k*SL<SPLITS
  Q=Int32(k*SL*M)
  Y.append(Q)
  mk=_aB(an+Q*4)
  ms.append(mk)
  ls.append(_aB(al+Q*4))
  if const_expr(k<E):
   os.append(list(_dm(F+Q*(BK*4)))+list(_dm(F+Q*(BK*4)+128)))
 for k in cutlass.range_constexpr(E,K):
  ax=Int32(cutlass.select_(ms[k]>N,Int32(1),Int32(0)))
  os.append(list(_bp(F+Y[k]*(BK*4),ax))+list(_bp(F+Y[k]*(BK*4)+128,ax)))
 mx=_dh(ms)
 for O in(8,16):
  if const_expr(O<8*SL):
   mx=cute.arch.fmax(mx,_f(mx,Int32(O)))
 aY=Z>>5
 aU=Z&31
 V=[Float32(0.0)]*8
 I=Float32(0.0)
 ay=Float32(0.0)
 for k in cutlass.range_constexpr(K):
  am=ms[k]>N
  w=_ay(cute.arch.fmax(ms[k]-mx,N))
  I=I+w*Float32(cutlass.select_(am,ls[k],ay))
  for i in cutlass.range_constexpr(8):
   V[i]=V[i]+w*Float32(cutlass.select_(am,os[k][i],ay))
 for O in(8,16):
  if const_expr(O<8*SL):
   I=I+_f(I,Int32(O))
   for i in cutlass.range_constexpr(8):
    V[i]=V[i]+_f(V[i],Int32(O))
 aM=vs*_dK(I)
 o=[_a9(V[i]*aM)for i in range(8)]
 ss=o[0]*o[0]
 for i in cutlass.range_constexpr(1,8):
  ss=cute.math.fma(o[i],o[i],ss)
 for O in(4,2,1):
  ss=ss+_f(ss,Int32(O))
 aK=_bf(cute.math.fma(ss,1.0/BK,_at))
 g=list(_t(aB[0]))+list(_t(aB[1]))+list(_t(aC[0]))+list(_t(aC[1]))
 y=[(o[i]*aK)*_bG(g[i])for i in range(8)]
 aw=ag==0
 if aw:
  aA=_g(out)+(Int64(au)*BK+4*dg)*2
  _al(aA,_v(y[0],y[1]),_v(y[2],y[3]))
  _al(aA+64,_v(y[4],y[5]),_v(y[6],y[7]))
@cute.jit
def _yh(part_o:cute.Tensor,part_m:cute.Tensor,part_l:cute.Tensor,qkv:cute.Tensor,v_scale:cute.Tensor,out:cute.Tensor,stream,SPLITS:cutlass.Constexpr,L:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SL:cutlass.Constexpr,NW:cutlass.Constexpr,E:cutlass.Constexpr):
 N=4*NW//SL
 I=(NW+NW*72)*4+32 if const_expr(SL>4)else 0
 F=dict(min_blocks_per_mp=_k,preferred_smem_carveout=100)
 _yg(part_o,part_m,part_l,qkv,v_scale,out,SPLITS,L,HQ,HKV,SL,NW,E).launch(grid=(out.shape[0]*(L*HQ//N),1,1),block=(32*NW,1,1),smem=I,stream=stream,use_pdl=True,**F)
_gA={}
def _A9(SPLITS,L,HQ,HKV,cfg=None):
 F,N,E=cfg or _pe(SPLITS)
 assert F&(F-1)==0 and(F<=4 or F==4*N)and(4*N//F)<=HQ and HQ%(4*N//F)==0,(F,N,HQ)
 O=(SPLITS,L,HQ,HKV,F,N,E)
 if O not in _gA:
  G=HQ//HKV
  B=cute.sym_int()
  po=cute.runtime.make_fake_tensor(Float32,(B,HKV,SPLITS,L*G,BK),stride=(HKV*SPLITS*L*G*BK,SPLITS*L*G*BK,L*G*BK,BK,1),assumed_align=16)
  V=[cute.runtime.make_fake_tensor(Float32,(B,HKV,SPLITS,L*G),stride=(HKV*SPLITS*L*G,SPLITS*L*G,L*G,1),assumed_align=16)for _ in range(2)]
  I=(2*HQ+2*HKV)*BK
  Z=cute.runtime.make_fake_tensor(BFloat16,(cute.sym_int(),I),stride=(I,1),assumed_align=16)
  vs=cute.runtime.make_fake_tensor(Float32,(),stride=(),assumed_align=4)
  Y=cute.runtime.make_fake_tensor(BFloat16,(B,L,HQ*BK),stride=(L*HQ*BK,HQ*BK,1),assumed_align=16)
  _gA[O]=cute.compile(_yh,po,V[0],V[1],Z,vs,Y,cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),SPLITS,L,HQ,HKV,F,N,E,options="--enable-tvm-ffi")
 return _gA[O]
_iJ=(1,8,24,64)
_cO=(1,3,7,11,15,23,31,47,63,95,127)
def _As(sliding,q_len):
 return _cO if q_len==1 else _iJ
def _fK(batch,sliding,q_len):
 I=1
 for F in _As(sliding,q_len):
  if batch<=F:
   return I
  I=F+1
 return I
_qm=math.log2(math.e)
def _zr(L,window,splits,chunk,attend,covers,maxb):
 hq,hkv,d=_ab
 combine=_A9(splits,L,hq,hkv)
 def plan(data):
  F=data["config"]
  ah=window+L-1 if window else data["page_table"].shape[1]*F["page_size"]
  if((F["num_q_heads"],F["num_kv_heads"],F["head_dim"])!=_ab or F["page_size"]!=1 or F["window"]!=window or bool(F["rope_theta"])!=bool(window)or not covers(ah)or F["batch"]>maxb):
   return _bk(data)
  O=F["batch"]
  ae=O*L
  N=data["qkv"].contiguous().view(ae,-1)
  Y=data["k_cache"].view(torch.uint8).view(-1,hkv*d)
  Z=data["v_cache"].view(torch.uint8).view(-1,hkv*d)
  I=torch.empty((O,hkv,splits,L*hq//hkv,d),dtype=torch.float32,device=N.device)
  V=torch.empty(I.shape[:4],dtype=torch.float32,device=N.device)
  Q=torch.empty(I.shape[:4],dtype=torch.float32,device=N.device)
  attend(N,Y,Z,data["page_table"],data["cache_seqlens"],data["k_scale"],data["v_scale"],data["cache_loc"],I,V,Q,F["sm_scale"]*F["qk_scale_factor"]*_qm)
  ag=torch.empty((O,L,hq*d),dtype=torch.bfloat16,device=N.device)
  combine(I,V,Q,N,data["v_scale"],ag)
  return ag
 return plan
def _B8(L,window,cfg,width):
 O,I,_=_ab
 N=next(t for t in _cO if cfg["batch"]<=t)
 F=-(-N//32)
 cfg=dict(cfg,batch=_fK(cfg["batch"],False,L))
 splits,chunk,_=_kR(cfg,width)
 return _zr(L,window,splits,chunk,_A8(L,window,1,O,I,splits,chunk,F),lambda span:_pd(L,window,splits,chunk,span),32*F)
_q9=(1,0,16,86001)
def _B7():
 I,F,N,O=_q9
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _B8(I,F,Q,O)
_qu=BK//_a
_m0=_aE("mul")
_mZ=_aE("add")
_cy=BK*_c
_mY={1:3,8:2}
_hU=228*1024
_hn=float("-inf")
_i9={}
_oc=2*20*32*4
def _uZ(L,WINDOW,CHUNK):
 return _lt(L,WINDOW)*2*_cy+(CHUNK+(BK if WINDOW>0 else 0))*4+128
def _kk():
 return _aq*(2*_cy+BK*4+4)+_oc+256+256
@cute.jit
def _mn(qa:cute.Tensor,ld:cute.Tensor,rowt:cute.Tensor,nrow:Int32,g:Int32,t:Int32,kc:Int64,vc:Int64,kscale:Float32,vscale:Float32,lane:Int32,nr:Int32):
 qw=[ld[k]for k in range(8)]
 w=[ld[8+k]for k in range(4)]
 ah=rowt[0]
 ae=lane>>4
 hh=(lane>>3)&1
 c=lane&7
 x=[]
 for m in cutlass.range_constexpr(4):
  a0,a1=_bc(qw[2*m])
  a2,a3=_bc(qw[2*m+1])
  x.append([a0,a1,a2,a3])
 s=[]
 for m in cutlass.range_constexpr(4):
  p=(x[m][0]*x[m][0]+x[m][1]*x[m][1])+(x[m][2]*x[m][2]+x[m][3]*x[m][3])
  s.append(p+_f(p,Int32(1)))
 v=(s[0]+s[2])+(s[1]+s[3])
 ss=v+_f(v,Int32(2))
 r=_bf(_mZ(ss*Float32(1.0/BK),Float32(_at)))
 for m in cutlass.range_constexpr(4):
  n=[_m0(e,r)for e in x[m]]
  qa[m*4]=_aQ(n[0],n[1])
  qa[m*4+2]=_aQ(n[2],n[3])
  qa[m*4+1]=Int32(0)
  qa[m*4+3]=Int32(0)
 if nrow!=0:
  y=[]
  for i in cutlass.range_constexpr(4):
   V,Q=_bc(w[i])
   y+=[V,Q]
  Y=(y[0]*y[0]+y[1]*y[1])+(y[2]*y[2]+y[3]*y[3])+((y[4]*y[4]+y[5]*y[5])+(y[6]*y[6]+y[7]*y[7]))
  for m in cutlass.range_constexpr(3):
   Y=Y+_f(Y,Int32(_qu>>(m+1)))
  rk=_bf(_mZ(Y*Float32(1.0/BK),Float32(_at)))
  F=ae!=0
  sc=Float32(cutlass.select_(F,vscale,kscale))
  rs=_bm(sc)
  q=[_b_(Float32(cutlass.select_(F,e,_m0(e,rk))),sc,rs)for e in y]
  V=_O(q[0],q[1],q[2],q[3])
  Q=_O(q[4],q[5],q[6],q[7])
  _al(cutlass.select_(F,vc,kc)+ah+Int64(hh*BK+c*_a),V,Q)
  _bO(nr+lane*8,V,Q)
@cute.jit
def _ua(qa:cute.Tensor,qkv:Int64,width:Int32,b:Int32,kvh:Int32,g:Int32,t:Int32,nrow:Int32,loc:Int64,kc:Int64,vc:Int64,kscale:Float32,vscale:Float32,lane:Int32,nr:Int32,HQ:cutlass.Constexpr):
 I=cute.make_rmem_tensor((12,),Int32)
 F=cute.make_rmem_tensor((1,),Int64)
 _fJ(I,F,qkv,width,b,kvh,g,t,nrow,loc,lane,HQ)
 _mn(qa,I,F,nrow,g,t,kc,vc,kscale,vscale,lane,nr)
@cute.jit
def _vP(st:Int32,kk:Int32,lane:Int32,nr:Int32):
 N,I=_ey(nr+lane*8)
 F=((lane>>3)&1)*4+((lane&7)>>1)
 _bO(st+(lane>>4)*_cy+kk*_c+((F^(kk&7))<<4)+(lane&1)*8,N,I)
@cute.jit
def _nG(st:Int32,pts:Int32,valid:Int32,kc:Int64,vc:Int64,tid:Int32,pol:Int64):
 Q=tid&7
 F=tid>>3
 I=st+F*_c+((Q^(F&7))<<4)
 for i in cutlass.range_constexpr(4):
  V=_n(pts+(F+16*i)*4)
  N=_U(Int32(F+16*i<valid),Int32(16),Int32(0))
  O=Int64(cutlass.max(V,Int32(0)))*(2*BK)+Q*16
  _bH(I+16*i*_c,kc+O,N,pol)
  _bH(I+16*i*_c+_cy,vc+O,N,pol)
@cute.kernel
def _uX(mQKV:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mLoc:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,HQ:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,MAXP:cutlass.Constexpr):
 _H()
 cute.arch.griddepcontrol_wait()
 F=_aq
 ah,_,_=cute.arch.thread_idx()
 c,_,_=cute.arch.block_idx()
 aR,_,_=cute.arch.grid_dim()
 cute.arch.griddepcontrol_launch_dependents()
 am=cutlass.memory.SmemAllocator()
 aG=am.allocate_array(Uint8,num_elems=F*2*_cy,byte_alignment=128).toint()
 az=am.allocate_array(Int32,num_elems=F*BK,byte_alignment=16).toint()
 aA=am.allocate_array(Int32,num_elems=F,byte_alignment=16).toint()
 xs=am.allocate_array(Uint8,num_elems=_oc,byte_alignment=16).toint()
 nr=am.allocate_array(Uint8,num_elems=256,byte_alignment=16).toint()
 an=ah>>5
 I=ah&31
 g=I>>2
 t=I&3
 h=an&1
 aC=an>>1
 nb=mLen.shape[0]
 bh=mLen.iterator.toint()
 aj=Int32(0)
 ae=Int32(0)
 nl=[]
 for p in cutlass.range_constexpr(MAXP):
  nl.append(_dO(bh+Int64(p*32+I)*4,Int32(p*32+I<nb),Int32(0)))
 for p in cutlass.range_constexpr(MAXP):
  tl=(nl[p]+(BK-1))//BK
  s_=tl
  m_=tl
  for k in cutlass.range_constexpr(5):
   s_=s_+_b8(s_,Int32(1<<k))
   m_=cutlass.max(m_,_b8(m_,Int32(1<<k)))
  aj=aj+s_
  ae=cutlass.max(ae,m_)
 w=cutlass.max((aj+aR-1)//aR,Int32(CHUNK//BK))
 w=cutlass.max(w,(ae+(SPLITS-2))//(SPLITS-1))
 Y=c*w
 g1=cutlass.min(Y+w,aj)
 if Y<g1:
  b=Int32(0)
  Z=Int32(0)
  cb=Int32(0)
  for p in cutlass.range_constexpr(MAXP):
   tl=(nl[p]+(BK-1))//BK
   aq=tl
   for k in cutlass.range_constexpr(5):
    up=_d8(aq,Int32(1<<k))
    aq=aq+_U(Int32(I>=(1<<k)),up,Int32(0))
   aE=_bZ(_aL(Int32(cb+aq<=Y)&Int32(p*32+I<nb)))
   au=cb+_K(aq,cutlass.max(aE-1,Int32(0)))
   Z=_U(Int32(aE>0),au,Z)
   b=b+aE
   cb=cb+_K(aq,Int32(31))
  n=Int32(0)
  for p in cutlass.range_constexpr(MAXP):
   n=_U(Int32((b>>5)==p),_K(nl[p],b&31),n)
  ak=_aB(mKs.iterator.toint())
  bD=scale_log2*ak
  aB=mQKV.iterator.toint()
  qw=mQKV.shape[1]
  aw=mPT.shape[1]
  aS=mPT.iterator.toint()
  kc=mK.iterator.toint()
  vc=mV.iterator.toint()
  O=g1-Y
  aP=h
  a8=mLoc.iterator.toint()
  aD=_aB(mVs.iterator.toint())
  aI=Int32(an==0)&Int32(Z+(n+BK-1)//BK<=g1)
  a7=cute.make_rmem_tensor((12,),Int32)
  aJ=cute.make_rmem_tensor((1,),Int64)
  _fJ(a7,aJ,aB,qw,b,aP,g,t,aI,a8,I,HQ)
  a9=_hQ()
  V=b
  Q=Z
  N=n
  for s in cutlass.range_constexpr(F-1):
   if s<O:
    if Y+s>=Q+(N+BK-1)//BK:
     Q=Q+(N+BK-1)//BK
     V=V+1
     N=Int32(0)
     for p in cutlass.range_constexpr(MAXP):
      N=_U(Int32((V>>5)==p),_K(nl[p],V&31),N)
     _cm(aB,qw,V,h,mLoc.iterator.toint(),I,HQ)
    _es(az+s*(BK*4),aA+s*4,aS,aw,V,(Y+s-Q)*BK,N,ah)
  _bi()
  _by(0)
  cute.arch.barrier()
  for s in cutlass.range_constexpr(F-1):
   if s<O:
    _nG(aG+s*(2*_cy),az+s*(BK*4),_n(aA+s*4),kc,vc,ah,a9)
   pe=s+F-1
   if pe<O:
    if Y+pe>=Q+(N+BK-1)//BK:
     Q=Q+(N+BK-1)//BK
     V=V+1
     N=Int32(0)
     for p in cutlass.range_constexpr(MAXP):
      N=_U(Int32((V>>5)==p),_K(nl[p],V&31),N)
     _cm(aB,qw,V,h,mLoc.iterator.toint(),I,HQ)
    _es(az+(pe%F)*(BK*4),aA+(pe%F)*4,aS,aw,V,(Y+pe-Q)*BK,N,ah)
   _bi()
  qa=cute.make_rmem_tensor((16,),Int32)
  _mn(qa,a7,aJ,aI,g,t,kc,vc,ak,aD,I,nr)
  o=cute.make_rmem_tensor((16,),Float32)
  ol=cute.make_rmem_tensor((2,),Float32)
  ag=cute.make_rmem_tensor((2,),Float32)
  for k in cutlass.range_constexpr(16):
   o[k]=Float32(0.0)
  for hd in cutlass.range_constexpr(2):
   ol[hd]=Float32(0.0)
   ag[hd]=Float32(_hn)
  tn=(n+BK-1)//BK
  xo=xs+h*(20*32*4)+I*4
  for it in cutlass.range(O,unroll=1):
   _by(F-2)
   cute.arch.barrier()
   ay=it+F-1
   if ay<O:
    _nG(aG+(ay%F)*(2*_cy),az+(ay%F)*(BK*4),_n(aA+(ay%F)*4),kc,vc,ah,a9)
   pe=ay+F-1
   if pe<O:
    if Y+pe>=Q+(N+BK-1)//BK:
     Q=Q+(N+BK-1)//BK
     V=V+1
     N=Int32(0)
     for p in cutlass.range_constexpr(MAXP):
      N=_U(Int32((V>>5)==p),_K(nl[p],V&31),N)
     _cm(aB,qw,V,h,mLoc.iterator.toint(),I,HQ)
    _es(az+(pe%F)*(BK*4),aA+(pe%F)*4,aS,aw,V,(Y+pe-Q)*BK,N,ah)
   _bi()
   ks=aG+(it%F)*(2*_cy)
   kt=(Y+it-Z)*BK
   if Y+it+1==Z+tn:
    if an==0:
     _vP(ks,n-1-kt,I,nr)
    cute.arch.barrier()
   if kt+aC*32<n:
    _qk(ks,ks+_cy,aC*32,kt+aC*32,qa,o,ol,ag,bD,I,h,n-1,n)
   if Y+it+1==cutlass.min(g1,Z+tn):
    a4=c-Z//w
    if aC==1:
     _mK(o,ag,ol,xo)
    cute.arch.barrier()
    if aC==0:
     _mL(o,ag,ol,xo)
     _ql(mO,mM,mL,o,ag,ol,((b*2+aP)*SPLITS+a4)*_a,I)
    if Z+tn<=g1:
     aQ=(Z+tn-1)//w-Z//w
     for i in cutlass.range(ah,(SPLITS-1-aQ)*2*_a,_c,unroll=1):
      e=i>>3
      bC=((b*2+(e&1))*SPLITS+aQ+1+(e>>1))*_a+(i&7)
      _bw(mM.iterator.toint()+Int64(bC)*4,Float32(_hn))
    if Y+it+1<g1:
     Z=Z+tn
     b=b+1
     n=Int32(0)
     for p in cutlass.range_constexpr(MAXP):
      n=_U(Int32((b>>5)==p),_K(nl[p],b&31),n)
     tn=(n+BK-1)//BK
     _ua(qa,aB,qw,b,aP,g,t,Int32(an==0)&Int32(Z+tn<=g1),a8,kc,vc,ak,aD,I,nr,HQ)
     for k in cutlass.range_constexpr(16):
      o[k]=Float32(0.0)
     for hd in cutlass.range_constexpr(2):
      ol[hd]=Float32(0.0)
      ag[hd]=Float32(_hn)
  _by(0)
@cute.jit
def _uY(mQKV:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mVs:cute.Tensor,mLoc:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,stream,HQ:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr,MAXP:cutlass.Constexpr):
 _uX(mQKV,mK,mV,mPT,mLen,mKs,mVs,mLoc,mO,mM,mL,scale_log2,HQ,SPLITS,CHUNK,MAXP).launch(use_pdl=True,grid=(_ad*_aq,1,1),block=(_c,1,1),smem=_kk(),stream=stream,min_blocks_per_mp=_aq,preferred_smem_carveout=100)
def _Bh(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MAXP):
 I=(L,WINDOW,P,HQ,HKV,SPLITS,CHUNK,MAXP)
 fn=_i9.get(I)
 if fn is None:
  assert L in(1,8)and HQ==_a*HKV and HKV%2==0 and CHUNK%BK==0,I
  assert not _gT(L,WINDOW,SPLITS,CHUNK)or WINDOW+L-1-SPLITS*CHUNK<=BK,(I,"the last split's remainder overflows its rows")
  aj=_mY[L]
  assert _cR(L,WINDOW,P)or aj*(_uZ(L,WINDOW,CHUNK)+_aY)<=(_hU),(I,"smem breaks the stated occupancy")
  M,D=L*_a,BK
  O,Y,N,V=cute.sym_int(),cute.sym_int(),cute.sym_int(),cute.sym_int()
  Q=(N,HKV,SPLITS,M,D)
  ah=_cR(L,WINDOW,P)
  if ah:
   assert HKV==2 and SPLITS>=2,I
   assert _aq*(_kk()+_aY)<=_hU,I
  F=(2*HQ+2*HKV)*D
  fn=cute.compile(_uY,_z(BFloat16,(O,F),(F,1)),_z(Uint8,(Y,HKV*D),(HKV*D,1)),_z(Uint8,(Y,HKV*D),(HKV*D,1)),_z(Int32,(N,V),(V,1)),_z(Int32,(N,),(1,)),_z(Float32,(),()),_z(Float32,(),()),_z(Int64,(O,),(1,)),_z(Float32,Q,(HKV*SPLITS*M*D,SPLITS*M*D,M*D,D,1)),_z(Float32,Q[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_z(Float32,Q[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),*((HQ,SPLITS,CHUNK,MAXP)),options="--enable-tvm-ffi")
  _i9[I]=fn
 return fn
_oH=float("-inf")
@cute.kernel
def _yu(part_o:cute.Tensor,part_m:cute.Tensor,part_l:cute.Tensor,qkv:cute.Tensor,v_scale:cute.Tensor,out:cute.Tensor,SPLITS:cutlass.Constexpr,L:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SL:cutlass.Constexpr,NW:cutlass.Constexpr,E:cutlass.Constexpr):
 _H()
 G=HQ//HKV
 M=L*G
 W=(2*HQ+2*HKV)*BK
 aM=4*NW//SL
 K=(SPLITS+SL-1)//SL
 ae,_,_=cute.arch.thread_idx()
 aH,_,_=cute.arch.block_idx()
 aF=ae>>3
 dg=ae&7
 ah=aF%SL
 ax=aH*aM+aF//SL
 hq=ax%HQ
 t=ax//HQ
 b=t//L
 r=(t%L)*G+hq%G
 aO=hq//G
 am=_g(qkv)+(Int64(t)*W+(HQ+2*HKV)*BK+hq*BK+4*dg)*2
 aD=_bX(am)
 aE=_bX(am+64)
 vs=_d7(_g(v_scale))
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 au=((b*HKV+aO)*SPLITS+ah)*M+r
 aq=_g(part_m)+Int64(au)*4
 an=_g(part_l)+Int64(au)*4
 I=_g(part_o)+(Int64(au)*BK+4*dg)*4
 F=Float32(_oH)
 ms,ls,os,Z=[],[],[],[]
 for k in cutlass.range_constexpr(K):
  al=const_expr((k+1)*SL<=SPLITS)
  Q=ah+k*SL<SPLITS
  V=Int32(k*SL*M)if al else Int32(cutlass.select_(Q,Int32(k*SL*M),Int32(0)))
  Z.append(V)
  mk=_aB(aq+V*4)
  ms.append(mk if al else Float32(cutlass.select_(Q,mk,F)))
  ls.append(_aB(an+V*4))
  if const_expr(k<E):
   os.append(list(_dm(I+V*(BK*4)))+list(_dm(I+V*(BK*4)+128)))
 for k in cutlass.range_constexpr(E,K):
  az=Int32(cutlass.select_(ms[k]>F,Int32(1),Int32(0)))
  os.append(list(_bp(I+Z[k]*(BK*4),az))+list(_bp(I+Z[k]*(BK*4)+128,az)))
 mx=_f_(ms)
 for O in(8,16):
  if const_expr(O<8*SL):
   mx=cute.arch.fmax(mx,_f(mx,Int32(O)))
 aZ=ae>>5
 aW=ae&31
 Y=[Float32(0.0)]*8
 N=Float32(0.0)
 aA=Float32(0.0)
 for k in cutlass.range_constexpr(K):
  ap=ms[k]>F
  w=_ay(cute.arch.fmax(ms[k]-mx,F))
  N=N+w*Float32(cutlass.select_(ap,ls[k],aA))
  for i in cutlass.range_constexpr(8):
   Y[i]=Y[i]+w*Float32(cutlass.select_(ap,os[k][i],aA))
 for O in(8,16):
  if const_expr(O<8*SL):
   N=N+_f(N,Int32(O))
   for i in cutlass.range_constexpr(8):
    Y[i]=Y[i]+_f(Y[i],Int32(O))
 aN=vs*_dK(N)
 o=[_a9(Y[i]*aN)for i in range(8)]
 ss=o[0]*o[0]
 for i in cutlass.range_constexpr(1,8):
  ss=cute.math.fma(o[i],o[i],ss)
 for O in(4,2,1):
  ss=ss+_f(ss,Int32(O))
 aL=_bf(cute.math.fma(ss,1.0/BK,_at))
 g=list(_t(aD[0]))+list(_t(aD[1]))+list(_t(aE[0]))+list(_t(aE[1]))
 y=[(o[i]*aL)*_bG(g[i])for i in range(8)]
 ay=ah==0
 if ay:
  aC=_g(out)+(Int64(ax)*BK+4*dg)*2
  _al(aC,_v(y[0],y[1]),_v(y[2],y[3]))
  _al(aC+64,_v(y[4],y[5]),_v(y[6],y[7]))
@cute.jit
def _yv(part_o:cute.Tensor,part_m:cute.Tensor,part_l:cute.Tensor,qkv:cute.Tensor,v_scale:cute.Tensor,out:cute.Tensor,stream,SPLITS:cutlass.Constexpr,L:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SL:cutlass.Constexpr,NW:cutlass.Constexpr,E:cutlass.Constexpr):
 N=4*NW//SL
 I=(NW+NW*72)*4+32 if const_expr(SL>4)else 0
 F=dict(min_blocks_per_mp=_k,preferred_smem_carveout=100)
 _yu(part_o,part_m,part_l,qkv,v_scale,out,SPLITS,L,HQ,HKV,SL,NW,E).launch(grid=(out.shape[0]*(L*HQ//N),1,1),block=(32*NW,1,1),smem=I,stream=stream,use_pdl=True,**F)
_gF={}
def _Bi(SPLITS,L,HQ,HKV,cfg=None):
 F,N,E=cfg or _pe(SPLITS)
 assert F&(F-1)==0 and(F<=4 or F==4*N)and(4*N//F)<=HQ and HQ%(4*N//F)==0,(F,N,HQ)
 O=(SPLITS,L,HQ,HKV,F,N,E)
 if O not in _gF:
  G=HQ//HKV
  B=cute.sym_int()
  po=cute.runtime.make_fake_tensor(Float32,(B,HKV,SPLITS,L*G,BK),stride=(HKV*SPLITS*L*G*BK,SPLITS*L*G*BK,L*G*BK,BK,1),assumed_align=16)
  V=[cute.runtime.make_fake_tensor(Float32,(B,HKV,SPLITS,L*G),stride=(HKV*SPLITS*L*G,SPLITS*L*G,L*G,1),assumed_align=16)for _ in range(2)]
  I=(2*HQ+2*HKV)*BK
  Z=cute.runtime.make_fake_tensor(BFloat16,(cute.sym_int(),I),stride=(I,1),assumed_align=16)
  vs=cute.runtime.make_fake_tensor(Float32,(),stride=(),assumed_align=4)
  Y=cute.runtime.make_fake_tensor(BFloat16,(B,L,HQ*BK),stride=(L*HQ*BK,HQ*BK,1),assumed_align=16)
  _gF[O]=cute.compile(_yv,po,V[0],V[1],Z,vs,Y,cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),SPLITS,L,HQ,HKV,F,N,E,options="--enable-tvm-ffi")
 return _gF[O]
_qt=math.log2(math.e)
def _zA(L,window,splits,chunk,attend,covers,maxb):
 hq,hkv,d=_ab
 combine=_Bi(splits,L,hq,hkv)
 def plan(data):
  F=data["config"]
  ah=window+L-1 if window else data["page_table"].shape[1]*F["page_size"]
  if((F["num_q_heads"],F["num_kv_heads"],F["head_dim"])!=_ab or F["page_size"]!=1 or F["window"]!=window or bool(F["rope_theta"])!=bool(window)or not covers(ah)or F["batch"]>maxb):
   return _bk(data)
  O=F["batch"]
  ae=O*L
  N=data["qkv"].contiguous().view(ae,-1)
  Y=data["k_cache"].view(torch.uint8).view(-1,hkv*d)
  Z=data["v_cache"].view(torch.uint8).view(-1,hkv*d)
  I=torch.empty((O,hkv,splits,L*hq//hkv,d),dtype=torch.float32,device=N.device)
  V=torch.empty(I.shape[:4],dtype=torch.float32,device=N.device)
  Q=torch.empty(I.shape[:4],dtype=torch.float32,device=N.device)
  attend(N,Y,Z,data["page_table"],data["cache_seqlens"],data["k_scale"],data["v_scale"],data["cache_loc"],I,V,Q,F["sm_scale"]*F["qk_scale_factor"]*_qt)
  ag=torch.empty((O,L,hq*d),dtype=torch.bfloat16,device=N.device)
  combine(I,V,Q,N,data["v_scale"],ag)
  return ag
 return plan
def _Cf(L,window,cfg,width):
 O,I,_=_ab
 N=next(t for t in _cO if cfg["batch"]<=t)
 F=-(-N//32)
 cfg=dict(cfg,batch=_fK(cfg["batch"],False,L))
 splits,chunk,_=_kR(cfg,width)
 return _zA(L,window,splits,chunk,_Bh(L,window,1,O,I,splits,chunk,F),lambda span:_pd(L,window,splits,chunk,span),32*F)
_ra=(1,0,32,86001)
def _Ce():
 I,F,N,O=_ra
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _Cf(I,F,Q,O)
_eU=BK//_a
_sp=_aE("mul")
_so=_aE("add")
@cute.kernel
def _yH(qkv:cute.Tensor,positions:cute.Tensor,cache_loc:cute.Tensor,k_scale:cute.Tensor,v_scale:cute.Tensor,k_cache:cute.Tensor,v_cache:cute.Tensor,qf:cute.Tensor,theta:Float32,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,ROPE:cutlass.Constexpr,PLANT:cutlass.Constexpr):
 _H()
 cute.arch.griddepcontrol_wait()
 F,_,_=cute.arch.thread_idx()
 aj,_,_=cute.arch.block_idx()
 cute.arch.griddepcontrol_launch_dependents()
 Y=(2*HQ+2*HKV)*BK
 ap=F%32
 Q=F//_eU
 c=F%_eU
 I=Int64(aj)
 w=_dV(_g(qkv)+(I*Y+Int64(F*_a))*2)
 ae=_cr(_g(cache_loc)+I*8)*(HKV*BK)
 ks=_bo(_g(k_scale))
 vs=_bo(_g(v_scale))
 x=[]
 for i in cutlass.range_constexpr(4):
  lo,hi=_bc(w[i])
  x+=[lo,hi]
 V=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  V=V+_f(V,Int32(_eU>>(m+1)))
 r=_bf(_so(V*Float32(1.0/BK),Float32(_at)))
 n=[_sp(v,r)for v in x]
 y=n
 ag=n if cutlass.const_expr(PLANT=="key_norope")else y
 if Q<HQ:
  _px(_g(qf)+(I*(HQ*BK)+Int64(F*_a))*2,_aQ(y[0],y[1]),_aQ(y[2],y[3]),_aQ(y[4],y[5]),_aQ(y[6],y[7]))
 else:
  if Q<HQ+HKV:
   rk=_bm(ks)
   q=[_b_(v,ks,rk)for v in ag]
   _al(_g(k_cache)+ae+Int64((Q-HQ)*BK+c*_a),_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7]))
  else:
   rv=_bm(vs)
   q=[_b_(v,vs,rv)for v in x]
   _al(_g(v_cache)+ae+Int64((Q-HQ-HKV)*BK+c*_a),_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7]))
@cute.jit
def _yI(qkv:cute.Tensor,positions:cute.Tensor,cache_loc:cute.Tensor,k_scale:cute.Tensor,v_scale:cute.Tensor,k_cache:cute.Tensor,v_cache:cute.Tensor,qf:cute.Tensor,theta:Float32,stream,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,ROPE:cutlass.Constexpr,PLANT:cutlass.Constexpr):
 _yH(qkv,positions,cache_loc,k_scale,v_scale,k_cache,v_cache,qf,theta,HQ,HKV,ROPE,PLANT).launch(use_pdl=True,grid=(qkv.shape[0],1,1),block=((HQ+2*HKV)*_eU,1,1),stream=stream)
_gI={}
def _Bx(HQ,HKV,ROPE,PLANT=None):
 I=(HQ,HKV,ROPE,PLANT)
 if I not in _gI:
  F=(HQ+2*HKV)*_eU
  assert F%32==0 and F<=1024,I
  assert ROPE in(0,1)and PLANT in _lI,I
  t,O=cute.sym_int(),cute.sym_int()
  N=(2*HQ+2*HKV)*BK
  def fake(dtype,shape,stride):
   return cute.runtime.make_fake_tensor(dtype,shape,stride=stride,assumed_align=16)
  _gI[I]=cute.compile(_yI,fake(BFloat16,(t,N),(N,1)),fake(Int64,(t,),(1,)),fake(Int64,(t,),(1,)),fake(Float32,(1,),(1,)),fake(Float32,(1,),(1,)),fake(Uint8,(O,HKV*BK),(HKV*BK,1)),fake(Uint8,(O,HKV*BK),(HKV*BK,1)),fake(Float16,(t,HQ,BK),(HQ*BK,BK,1)),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),HQ,HKV,ROPE,PLANT,options="--enable-tvm-ffi")
 return _gI[I]
_bM=_a*_a
_v16f_av_Cfg=collections.namedtuple("_v16f_av_Cfg","NS LA RB OCC PREG CREG LREG")
_ep=_v16f_av_Cfg(NS=4,LA=3,RB=8,OCC=2,PREG=32,CREG=104,LREG=80)
_oQ=1.0/256
_jT=float("-inf")
_jb=1<<24
_hY=None
_aJ=_ep.OCC
_nK=384*_aJ
_qJ,_qI,_zP=32,104,80
_jc={}
assert BK in(64,128)
assert _aJ==2,"_v16f_av_schedule computes two virtual CTAs"
assert _ep.RB>=_ep.LA+1+_ep.NS,"dynamic key ring distance"
def _dz(window):
 return _ep
def _mp(C):
 return _aJ*(2*C.NS*BK*_c+2*_b*_I*BK+2*_bM*BK+C.RB*BK*4+2*C.NS*8+_V*4+8*_e*4+C.RB*4)+1024
def _tg(cfg,page_table_width):
 Q=cfg["window"]
 V,F=cfg["batch"],cfg["num_kv_heads"]//2
 N=_ad*_dz(Q).OCC//F
 O=max(1,N//V)
 I=(11*O+9)//10+1
 return I,-(-(-(-_jb//I))//BK)*BK,(N,1,F)
def _wD(window,splits,chunk):
 return window==0 and splits*chunk>=_jb
@cute.jit
def _fd(ring:Int32,pt_row:Int64,i:Int32,key0:Int32,n:Int32,tid:Int32,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 if tid<BK:
  F=key0+tid
  N=Int32(F<n)
  I=F
  _dN(ring+((i&(_dz(WINDOW).RB-1))*BK+tid)*4,pt_row+Int64(I*N)*4,N*4)
@cute.jit
def _pD(kbase:Int32,vbase:Int32,ring:Int32,kc:Int64,vc:Int64,i:Int32,key0:Int32,n:Int32,tid:Int32,pair:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 ch=tid&7
 F=tid>>3
 C=_dz(WINDOW)
 I=(i%C.NS)*(BK*_c)+F*_c+((ch^(F&7))<<4)
 N=_hQ()
 Y=ring+(i&(C.RB-1))*(BK*4)
 V=[_n(Y+(F+16*u)*4)for u in range(BK//16)]
 for u in cutlass.range_constexpr(BK//16):
  kk=F+16*u
  ag=key0+kk
  ah=V[u]
  Q=Int32(ag<n)
  O=Int64(ah*Q)*(HKV*BK)+pair*_c+ch*16
  _bH(kbase+I+u*16*_c,kc+O,Q*16,N)
  _bH(vbase+I+u*16*_c,vc+O,Q*16,N)
@cute.jit
def _lk(mClaim:cute.Tensor,dk:Int32,j:Int32,live:Int32,pend:Int32,dyn:Int32,key0:Int32,ncl:Int32,bl:Int32,tid:Int32,bar:Int32):
 I=dk+(j&(_ep.RB-1))*4
 if tid==0:
  N=Int32(-1)
  if live!=0:
   F=mClaim.iterator.toint()+Int64(bl)*4
   k=pend
   if k<0:
    k=_bF(F,Int32(1))
   pend=Int32(-1)
   if k<dyn:
    N=key0+k*BK
    pend=_bF(F,Int32(1))
   if k==dyn+ncl-1:
    _aU(F,Int32(0))
  _x(I,N)
 _M(bar,Int32(128))
 return _n(I),pend
@cute.jit
def _wF(mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mClaim:cute.Tensor,ring:Int32,kbase:Int32,vbase:Int32,full:Int32,empty:Int32,dk:Int32,tid:Int32,pair:Int32,b0:Int32,k0:Int32,n0:Int32,ntiles:Int32,dyn:Int32,key0d:Int32,ncl:Int32,bl:Int32,nl:Int32,dpool:Int32,bar:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 C=_dz(WINDOW)
 pt=mPT.iterator.toint()
 V=Int64(mPT.shape[1])*4
 Y,Z,ne=b0,k0,n0
 for u in cutlass.range_constexpr(C.LA):
  if u<ntiles:
   _fd(ring,pt+Int64(Y)*V,Int32(u),Z,ne,tid,P,WINDOW)
   Y,Z,ne=_f9(mLen,Y,Z,ne,dpool,WINDOW)
 cute.arch.griddepcontrol_wait()
 ah=pt+Int64(bl)*V
 O=dyn
 Q=Int32(-1)
 for u in cutlass.range_constexpr(C.LA):
  if dyn!=0:
   if u>=ntiles:
    F,Q=_lk(mClaim,dk,Int32(u),O,Q,dyn,key0d,ncl,bl,tid,bar)
    O=Int32(F>=0)
    if F>=0:
     _fd(ring,ah,Int32(u),F,nl,tid,P,WINDOW)
 _a4()
 _M(Int32(1),Int32(128*_aJ))
 kc=mK.iterator.toint()
 vc=mV.iterator.toint()
 bg,kg,ng=b0,k0,n0
 for i in cutlass.range(ntiles,unroll=1):
  if i+C.LA<ntiles:
   _fd(ring,pt+Int64(Y)*V,i+C.LA,Z,ne,tid,P,WINDOW)
   Y,Z,ne=_f9(mLen,Y,Z,ne,dpool,WINDOW)
  elif dyn!=0:
   F,Q=_lk(mClaim,dk,i+C.LA,O,Q,dyn,key0d,ncl,bl,tid,bar)
   O=Int32(F>=0)
   if F>=0:
    _fd(ring,ah,i+C.LA,F,nl,tid,P,WINDOW)
  if i>=C.LA:
   _h(full+((i-C.LA)%C.NS)*8,((i-C.LA)//C.NS)&1)
  if i>=C.NS:
   _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
  _pD(kbase,vbase,ring,kc,vc,i,kg,ng,tid,pair,HKV,P,WINDOW)
  _Y(full+(i%C.NS)*8)
  bg,kg,ng=_f9(mLen,bg,kg,ng,dpool,WINDOW)
 if dyn!=0:
  i=ntiles
  F=_n(dk+(i&(C.RB-1))*4)
  while F>=0:
   ag,Q=_lk(mClaim,dk,i+C.LA,O,Q,dyn,key0d,ncl,bl,tid,bar)
   O=Int32(ag>=0)
   if ag>=0:
    _fd(ring,ah,i+C.LA,ag,nl,tid,P,WINDOW)
   if i>=C.LA:
    _h(full+((i-C.LA)%C.NS)*8,((i-C.LA)//C.NS)&1)
   if i>=C.NS:
    _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
   _pD(kbase,vbase,ring,kc,vc,i,F,nl,tid,pair,HKV,P,WINDOW)
   if tid==0:
    _eK(full+(i%C.NS)*8)
    _J(full+(i%C.NS)*8)
   else:
    _Y(full+(i%C.NS)*8)
   i=i+1
   F=_n(dk+(i&(C.RB-1))*4)
  if i>=C.NS:
   _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
  _J(full+(i%C.NS)*8)
@cute.jit
def _ft(acc:cute.Tensor,kt:Int32,t:Int32,w:Int32,seq:Int32,c1:Int32,WINDOW:cutlass.Constexpr):
 for N in cutlass.range_constexpr(2):
  j=2*w+N
  O=seq+j
  Q=Int32(0)
  for c in cutlass.range_constexpr(BK//8):
   for I in cutlass.range_constexpr(2):
    F=kt+2*t+I+8*c
    i=I+2*N+4*c
    acc[i]=_bj(Int32(F<=O)&Int32(F>=Q),acc[i])
@cute.jit
def _dA(kt:Int32,seq:Int32,c1:Int32,WINDOW:cutlass.Constexpr)->Int32:
 F=Int32(kt+BK>seq+1)
 return F
@cute.jit
def _rI(tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,acc_S:cute.Tensor,acc_O:cute.Tensor,tOrP:cute.Tensor,tSrQ:cute.Tensor,tSrK:cute.Tensor,tOrVt:cute.Tensor,mrun:cute.Tensor,alpha:cute.Tensor,c:Float32,vbase:Int32,vt_head:Int32,full:Int32,empty:Int32,bar:Int32,h:Int32,w:Int32,lane:Int32,t:Int32,g:Int32,kt:Int32,seq:Int32,kend:Int32,MASK:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 C=_dz(WINDOW)
 s=g%C.NS
 _h(full+s*8,(g//C.NS)&1)
 _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
 _ba(vbase+s*(BK*_c),vt_head+(g&1)*(_I*BK),h,w,lane)
 _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,_b*h+((g-1)&1))
 warpgroup.wait_group(1)
 if lane==0:
  _J(empty+s*8)
 if const_expr(MASK):
  if _dA(kt,seq,kend,WINDOW)!=0:
   _ft(acc_S,kt,t,w,seq,kend,WINDOW)
 _bt(acc_S,mrun,alpha,c)
 warpgroup.wait_group(0)
 _j()
 _M(bar,Int32(128))
 if _aC(cutlass.min(alpha[0],alpha[1]))!=0:
  _cP(acc_O,alpha)
 _bn(acc_S,tOrP)
@cute.jit
def _zR(tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,acc_S:cute.Tensor,acc_O:cute.Tensor,tOrP:cute.Tensor,tSrQ:cute.Tensor,tSrK:cute.Tensor,tOrVt:cute.Tensor,mrun:cute.Tensor,alpha:cute.Tensor,c:Float32,vbase:Int32,vt_head:Int32,full:Int32,empty:Int32,bar:Int32,h:Int32,w:Int32,lane:Int32,t:Int32,gi0:Int32,ntiles:Int32,kt0:Int32,seq:Int32,kend:Int32,dyn:Int32,dk:Int32,WINDOW:cutlass.Constexpr):
 C=_dz(WINDOW)
 Q=gi0%C.NS
 _h(full+Q*8,(gi0//C.NS)&1)
 _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,Q)
 _ba(vbase+Q*(BK*_c),vt_head+(gi0&1)*(_I*BK),h,w,lane)
 _j()
 warpgroup.wait_group(0)
 if lane==0:
  _J(empty+Q*8)
 if _dA(kt0,seq,kend,WINDOW)!=0:
  _ft(acc_S,kt0,t,w,seq,kend,WINDOW)
 _bt(acc_S,mrun,alpha,c)
 _M(bar,Int32(128))
 _bn(acc_S,tOrP)
 F=kt0
 I=cutlass.min(cutlass.max((cutlass.max(seq+1-BK-kt0,Int32(-BK))+BK)//BK-1,Int32(0)),ntiles-1)
 for g in cutlass.range(gi0+1,gi0+1+I,unroll=1):
  F=F+BK
  _rI(tiled_mma_qk,tiled_mma_pv,acc_S,acc_O,tOrP,tSrQ,tSrK,tOrVt,mrun,alpha,c,vbase,vt_head,full,empty,bar,h,w,lane,t,g,F,seq,kend,False,WINDOW)
 for g in cutlass.range(gi0+1+I,gi0+ntiles,unroll=1):
  F=F+BK
  _rI(tiled_mma_qk,tiled_mma_pv,acc_S,acc_O,tOrP,tSrQ,tSrK,tOrVt,mrun,alpha,c,vbase,vt_head,full,empty,bar,h,w,lane,t,g,F,seq,kend,True,WINDOW)
 V=gi0+ntiles-1
 if dyn!=0:
  g=gi0+ntiles
  _h(full+(g%C.NS)*8,(g//C.NS)&1)
  F=_n(dk+(g&(C.RB-1))*4)
  while F>=0:
   s=g%C.NS
   _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
   _ba(vbase+s*(BK*_c),vt_head+(g&1)*(_I*BK),h,w,lane)
   _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,_b*h+((g-1)&1))
   warpgroup.wait_group(1)
   if lane==0:
    _J(empty+s*8)
   if _dA(F,seq,kend,WINDOW)!=0:
    _ft(acc_S,F,t,w,seq,kend,WINDOW)
   _bt(acc_S,mrun,alpha,c)
   warpgroup.wait_group(0)
   _j()
   _M(bar,Int32(128))
   if _aC(cutlass.min(alpha[0],alpha[1]))!=0:
    _cP(acc_O,alpha)
   _bn(acc_S,tOrP)
   g=g+1
   _h(full+(g%C.NS)*8,(g//C.NS)&1)
   F=_n(dk+(g&(C.RB-1))*4)
  V=g-1
 _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,_b*h+(V&1))
 warpgroup.wait_group(0)
@cute.jit
def _zQ(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,acc_O:cute.Tensor,mrun:cute.Tensor,b:Int32,kvh:Int32,slot:Int32,w:Int32,g:Int32,t:Int32,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 O=((b*HKV+kvh)*SPLITS+slot)*_bM+16*w+g
 I=Float32(_oQ)
 for N in cutlass.range_constexpr(2):
  F=O+8*N
  V=mO.iterator.toint()+Int64(F)*(BK*4)+t*16
  for Q in cutlass.range_constexpr(4):
   e=2*N+8*Q
   _bx(V+Q*64,acc_O[e]*I,acc_O[e+4]*I,acc_O[e+1]*I,acc_O[e+5]*I)
  if t==0:
   _bw(mM.iterator.toint()+Int64(F)*4,mrun[N])
   _bw(mL.iterator.toint()+Int64(F)*4,acc_O[2*N+32]*I)
@cute.jit
def _u3(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,b:Int32,pair:Int32,slot:Int32,tid:Int32,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 F=((b*HKV+pair*2)*SPLITS+slot)*_bM
 if tid<2*_bM:
  I=F+(tid>>6)*(SPLITS*_bM)+(tid&(_bM-1))
  _bw(mM.iterator.toint()+Int64(I)*4,Float32(_jT))
@cute.jit
def _wE(mQ:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK:cute.Tensor,sVt:cute.Tensor,sQ:cute.Tensor,vbase:Int32,vtbase:Int32,full:Int32,empty:Int32,rec:Int32,seg:Int32,dk:Int32,tid:Int32,h:Int32,v:Int32,pair:Int32,WINDOW:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 tw=tid-128*(h+1)
 an=pair*2+h
 I=tiled_mma_qk.get_slice(tw)
 F=tiled_mma_pv.get_slice(tw)
 au=I.make_fragment_B(I.partition_B(sK))
 aw=I.make_fragment_A(I.partition_A(sQ))
 al=F.make_fragment_B(F.partition_B(sVt))
 aq=F.make_fragment_A(F.partition_shape_A((_bM,BK)))
 ag=cute.make_rmem_tensor(I.partition_shape_C((_bM,BK)),Float32)
 N=cute.make_rmem_tensor(F.partition_shape_C((_bM,_I)),Float32)
 O=cute.make_rmem_tensor((2,),Float32)
 ah=cute.make_rmem_tensor((2,),Float32)
 c=scale_log2*_aB(mKs.iterator.toint())
 cute.arch.griddepcontrol_wait()
 am=Int32(2)+2*v+h
 ak=sQ.iterator.toint()+h*(_bM*BK)
 Q=vtbase+h*(_b*_I*BK)
 _x(seg,_n(rec))
 _x(seg+4,Int32(0))
 _x(seg+8,_n(rec+4))
 _x(seg+12,_n(rec+20))
 while _n(seg+4)<_n(rec+16):
  b=_n(seg)
  gi=_n(seg+4)
  kt=_n(seg+8)
  n=_n(rec+8)
  V=_n(rec+12)
  Y=_n(rec+16)
  if const_expr(WINDOW==0):
   n=_aw(mLen.iterator.toint()+Int64(b)*4)
   V=n
   sb=_de(n,_n(rec+44))
   Y=cutlass.min(Y-gi,(sb+BK-1)//BK-kt//BK)
  _x(seg+4,gi+Y)
  aC=_hD()&127
  for u in cutlass.range_constexpr(_bM*BK//8//128):
   i=u*128+aC
   r=i>>3
   cq=i&7
   aA=mQ.iterator.toint()+((Int64(b*_a+(r>>3))*HQ+an*_a+(r&7))*BK+8*cq)*2
   x0,x1,x2,x3=_iZ(aA)
   _dv(ak+r*BK+(((cq>>1)^((r>>1)&3))<<4)+(cq&1)*8,_a8(x0,x1),_a8(x2,x3))
  _j()
  _M(am,Int32(128))
  for i in cutlass.range_constexpr(cute.size(N)):
   N[i]=Float32(0.0)
  for v1 in cutlass.range_constexpr(2):
   O[v1]=Float32(_jT)
  ae=_hD()&127
  ay=_n(rec+24)*Int32(gi+Y>=_n(rec+16))
  _zR(tiled_mma_qk,tiled_mma_pv,ag,N,aq,aw,au,al,O,ah,c,vbase,Q,full,empty,am,h,ae>>5,ae&31,ae&3,gi,Y,kt,n-_a,V,ay,dk,WINDOW)
  b=_n(seg)
  Z=_hD()&127
  _zQ(mO,mM,mL,N,O,b,an,_n(seg+12),Z>>5,(Z>>2)&7,Z&3,HKV,SPLITS)
  _x(seg,b+1)
  _x(seg+8,Int32(0))
  _x(seg+12,Int32(0))
@cute.jit
def _v16f_av_schedule(mLen:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,cta0:Int32,tid:Int32,pair:Int32,CTAS:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 B=mLen.shape[0]
 am=mLen.iterator.toint()
 Z=tid&31
 ak=(B+31)//32
 aQ=_aw(am+Int64(cutlass.min(Z,B-1))*4)
 O,ah,an=Int32(0),Int32(0),Int32(1<<30)
 for r in cutlass.range(ak,unroll=1):
  i=r*32+Z
  ln=aQ
  if r>0:
   ln=_aw(am+Int64(cutlass.min(i,B-1))*4)
  tl=(ln+BK-1)//BK*Int32(i<B)
  tm=tl
  tn=tl+Int32(1<<30)*Int32(i>=B)
  for d in cutlass.range_constexpr(5):
   tl=tl+_b8(tl,Int32(1<<d))
   tm=cutlass.max(tm,_b8(tm,Int32(1<<d)))
   tn=cutlass.min(tn,_b8(tn,Int32(1<<d)))
  O=O+tl
  ah=cutlass.max(ah,tm)
  an=cutlass.min(an,tn)
 ap=max(SPLITS-1,1)
 W0=cutlass.max((O+CTAS-1)//CTAS,(ah+ap-1)//ap)
 D=Int32(_aP*CTAS)//B
 D=D*Int32(B<=_a2)*Int32(an-D>=W0)
 W=cutlass.max((O-B*D+CTAS-1)//CTAS,(ah-D+ap-1)//ap)
 ag=O-B*D
 V=cta0*W
 Y=V+W
 ay=cutlass.max(cutlass.min(V+W,ag)-V,Int32(0))
 az=cutlass.max(cutlass.min(Y+W,ag)-Y,Int32(0))
 ea=V+ay-1
 eb=Y+az-1
 aG,aw,na,aH,ax,nb,aU=Int32(0),Int32(0),Int32(0),Int32(0),Int32(0),Int32(0),Int32(0)
 aI,aM,aO,aK,aS=Int32(0),Int32(0),Int32(0),Int32(0),Int32(0)
 aJ,aN,aP,aL,aT=Int32(0),Int32(0),Int32(0),Int32(0),Int32(0)
 for r in cutlass.range(ak,unroll=1):
  i=r*32+Z
  ln=aQ
  if r>0:
   ln=_aw(am+Int64(cutlass.min(i,B-1))*4)
  tl=(ln+BK-1)//BK*Int32(i<B)
  dl=D*Int32(i<B)
  st=tl-dl
  I=st
  for d in cutlass.range_constexpr(5):
   I=I+_d8(I,Int32(1<<d))*Int32(Z>=(1<<d))
  I=I+aU
  N=I-st
  if tid<32:
   aR=I//W-N//W+Int32(I==ag)*Int32(ag%W!=0)
   ha=_aL(Int32(i<B)&Int32(N<=V)&Int32(V<I))
   if ha!=0:
    F=_bZ((ha&(Int32(0)-ha))-1)
    aG=r*32+F
    aw=_K(N,F)
    na=_K(ln,F)
   hb=_aL(Int32(i<B)&Int32(N<=Y)&Int32(Y<I))
   if hb!=0:
    F=_bZ((hb&(Int32(0)-hb))-1)
    aH=r*32+F
    ax=_K(N,F)
    nb=_K(ln,F)
   la=_aL(Int32(i<B)&Int32(ay>0)&Int32(N<=ea)&Int32(ea<I))
   if la!=0:
    F=_bZ((la&(Int32(0)-la))-1)
    aI=r*32+F
    aM=_K(dl,F)
    aO=_K(st,F)*BK
    aK=_K(aR,F)
    aS=_K(ln,F)
   lb=_aL(Int32(i<B)&Int32(az>0)&Int32(N<=eb)&Int32(eb<I))
   if lb!=0:
    F=_bZ((lb&(Int32(0)-lb))-1)
    aJ=r*32+F
    aN=_K(dl,F)
    aP=_K(st,F)*BK
    aL=_K(aR,F)
    aT=_K(ln,F)
  aC=(I-1)//W-N//W
  for v in cutlass.range_constexpr(_aJ):
   sl=(cta0+v-(i*SPLITS)%CTAS+CTAS)%CTAS
   Q=_aL(Int32(i<B)&Int32(sl<SPLITS)&Int32(sl>aC))
   while Q!=0:
    F=_bZ((Q&(Int32(0)-Q))-1)
    _u3(mO,mM,mL,r*32+F,pair,_K(sl,F),tid,HKV,SPLITS)
    Q=Q&(Q-1)
  aU=_K(I,Int32(31))
 return((aG,V-aw,ay,cta0-aw//W,na,aM,aO,aK,aI,aS,D),(aH,Y-ax,az,cta0+1-ax//W,nb,aN,aP,aL,aJ,aT,D))
@cute.kernel
def _yD(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mClaim:cute.Tensor,scale_log2:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK_layout:cute.ComposedLayout,sVt_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 assert WINDOW==0,"the balanced family serves full layers"
 C=_dz(WINDOW)
 KS=C.NS*BK*_c
 aq=2*_b*_I*BK
 QS=2*_bM*BK
 BS=2*C.NS*8
 I,_,_=cute.arch.thread_idx()
 aD,_,ag=cute.arch.block_idx()
 cute.arch.griddepcontrol_launch_dependents()
 F=cutlass.memory.SmemAllocator()
 aj=F.allocate_array(Uint8,num_elems=_aJ*KS,byte_alignment=1024)
 am=F.allocate_array(Uint8,num_elems=_aJ*KS,byte_alignment=1024)
 Z=F.allocate_array(Uint8,num_elems=_aJ*aq,byte_alignment=1024)
 ax=F.allocate_array(Uint8,num_elems=_aJ*QS,byte_alignment=1024)
 az=F.allocate_array(Int32,num_elems=_aJ*C.RB*BK,byte_alignment=16).toint()
 N=F.allocate_array(cutlass.Int64,num_elems=_aJ*2*C.NS,byte_alignment=8).toint()
 au=F.allocate_array(Int32,num_elems=_aJ*_V,byte_alignment=16).toint()
 aA=F.allocate_array(Int32,num_elems=_aJ*8*_e,byte_alignment=16).toint()
 ay=F.allocate_array(Int32,num_elems=_aJ*C.RB,byte_alignment=16).toint()
 aw=_v16f_av_schedule(mLen,mO,mM,mL,aD*_aJ,I,ag,_ad*C.OCC//(HKV//2),HKV,SPLITS)
 Q=Int32(0)
 for v in cutlass.range_constexpr(_aJ):
  b,t0,nt,aB,n,dl,kl,cl,bl,nl,ah=aw[v]
  Q=Q+nt
  if I==0:
   r=au+v*(_V*4)
   _x(r,b)
   _x(r+4,t0*BK)
   _x(r+8,n)
   _x(r+12,_de(n,ah))
   _x(r+16,nt)
   _x(r+20,aB)
   _x(r+24,dl)
   _x(r+28,kl)
   _x(r+32,cl)
   _x(r+36,bl)
   _x(r+40,nl)
   _x(r+44,ah)
 if Q>0:
  if I==0:
   for s in cutlass.range_constexpr(_aJ*C.NS):
    _L(N+(s//C.NS)*BS+(s%C.NS)*8,Int32(128))
    _L(N+(s//C.NS)*BS+(C.NS+s%C.NS)*8,Int32(8))
   _bI()
  ae=Z.toint()
  if I<128:
   ak=8*BK//16
   nb=2*_b*_aJ
   for k in cutlass.range_constexpr(-(-nb*ak//128)):
    i=k*128+I
    if i<nb*ak:
     _dP(ae+(i//ak)*(_I*BK)+64*BK+(i%ak)*16,Int32(_e5))
   _j()
  cute.arch.sync_threads()
  O=cute.arch.make_warp_uniform(I//128)
  if O<_aJ:
   cute.arch.setmaxregister_decrease(_qJ)
   r=au+O*(_V*4)
   _wF(mK,mV,mPT,mLen,mClaim,az+O*(C.RB*BK*4),aj.toint()+O*KS,am.toint()+O*KS,N+O*BS,N+O*BS+C.NS*8,ay+O*(C.RB*4),I-128*O,ag,_n(r),_n(r+4),_n(r+12),_n(r+16),_n(r+24),_n(r+28),_n(r+32),_n(r+36),_n(r+40),_n(r+44),Int32(6)+O,HKV,P,WINDOW)
  else:
   cute.arch.setmaxregister_increase(_qI)
   v=(O-_aJ)>>1
   sK=cute.make_tensor(cute.recast_ptr(aj+cute.assume(v*KS,divby=1024),sK_layout.inner,dtype=_u),sK_layout.outer)
   aG=cute.make_tensor(cute.recast_ptr(Z+cute.assume(v*aq,divby=1024),sVt_layout.inner,dtype=_u),sVt_layout.outer)
   sQ=cute.make_tensor(cute.recast_ptr(ax+cute.assume(v*QS,divby=1024),sQ_layout.inner,dtype=_u),sQ_layout.outer)
   aH=aA+(cute.arch.make_warp_uniform(I//32)-4*_aJ)*(_e*4)
   _wE(mQ,mLen,mKs,mO,mM,mL,scale_log2,tiled_mma_qk,tiled_mma_pv,sK,aG,sQ,am.toint()+v*KS,ae+v*aq,N+v*BS,N+v*BS+C.NS*8,au+v*(_V*4),aH,ay+v*(C.RB*4),I-128*(_aJ-1+2*v),(O-_aJ)&1,v,ag,WINDOW,HQ,HKV,SPLITS)
@cute.jit
def _yE(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mClaim:cute.Tensor,scale_log2:Float32,stream,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 C=_dz(WINDOW)
 K=cute.nvgpu.OperandMajorMode.K
 Z=warpgroup.OperandSource.RMEM
 I=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_bM,BK))
 F=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_bM,_I),a_source=Z)
 N=warpgroup.SmemLayoutAtomKind
 Q=cute.tile_to_shape(warpgroup.make_smem_layout_atom(N.K_SW128,_u),(BK,_c,C.NS),(0,1,2))
 Y=N.K_SW64
 O=cute.tile_to_shape(warpgroup.make_smem_layout_atom(Y,_u),(_I,BK,2*_b),(0,1,2))
 V=cute.tile_to_shape(warpgroup.make_smem_layout_atom(N.K_SW64,_u),(_bM,BK,2),(0,1,2))
 _yD(mQ,mK,mV,mPT,mLen,mKs,mO,mM,mL,mClaim,scale_log2,I,F,Q,O,V,WINDOW,P,HQ,HKV,SPLITS,CHUNK).launch(grid=(_ad*C.OCC//(HKV//2)//_aJ,1,HKV//2),block=(_nK,1,1),smem=_mp(C),stream=stream,use_pdl=True,min_blocks_per_mp=1,preferred_smem_carveout=100)
def _pC():
 global _hY
 if _hY is None:
  _hY=torch.zeros(_a2,dtype=torch.int32,device="cuda")
  torch.cuda.synchronize()
 return _hY
def _Bv(WINDOW,P,HQ,HKV,SPLITS,CHUNK):
 F=(WINDOW,P,HQ,HKV,SPLITS,CHUNK)
 V=_jc.get(F)
 if V is None:
  assert HQ==_a*HKV and HKV%2==0 and CHUNK%BK==0,F
  C=_dz(WINDOW)
  N=not _wD(WINDOW,SPLITS,CHUNK)
  aj=(_mp)(C)
  assert(1)*(aj+2048)<=228*1024,(F,"smem breaks the stated occupancy")
  assert N or _ad*C.OCC//(HKV//2)%_aJ==0,(F,"virtual CTAs per pair")
  assert N or HKV==2,(F,"the balanced family's claim counters serve one kv-head pair")
  M,D=_bM,BK
  ag,ae,I,Q=cute.sym_int(),cute.sym_int(),cute.sym_int(),cute.sym_int()
  O=(I,HKV,SPLITS,M,D)
  Z=[_z(Float16,(ag,HQ,D),(HQ*D,D,1)),_z(Uint8,(ae,HKV*D),(HKV*D,1)),_z(Uint8,(ae,HKV*D),(HKV*D,1)),_z(Int32,(I,Q),(Q,1)),_z(Int32,(I,),(1,)),_z(Float32,(),()),_z(Float32,O,(HKV*SPLITS*M*D,SPLITS*M*D,M*D,D,1)),_z(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_z(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1))]
  if not N:
   Z.append(_z(Int32,(_a2,),(1,)))
  V=cute.compile(_yE,*Z,Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),WINDOW,P,HQ,HKV,SPLITS,CHUNK,options="--enable-tvm-ffi --ptxas-options '-O1'")
  if not N:
   V=(lambda f:lambda*a:f(*a[:9],_pC(),a[9]))(V)
  _jc[F]=V
 return V
_oR=float("-inf")
def _pE(SPLITS):
 F=10
 I=1
 while I<32 and I*F<SPLITS:
  I*=2
 K=(SPLITS+I-1)//I
 return I,1,K
@cute.kernel
def _yF(part_o:cute.Tensor,part_m:cute.Tensor,part_l:cute.Tensor,qkv:cute.Tensor,v_scale:cute.Tensor,out:cute.Tensor,SPLITS:cutlass.Constexpr,L:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SL:cutlass.Constexpr,NW:cutlass.Constexpr,E:cutlass.Constexpr):
 _H()
 G=HQ//HKV
 M=L*G
 W=(2*HQ+2*HKV)*BK
 aM=4*NW//SL
 K=(SPLITS+SL-1)//SL
 ae,_,_=cute.arch.thread_idx()
 aH,_,_=cute.arch.block_idx()
 aF=ae>>3
 dg=ae&7
 ah=aF%SL
 ax=aH*aM+aF//SL
 hq=ax%HQ
 t=ax//HQ
 b=t//L
 r=(t%L)*G+hq%G
 aO=hq//G
 am=_g(qkv)+(Int64(t)*W+(HQ+2*HKV)*BK+hq*BK+4*dg)*2
 aD=_bX(am)
 aE=_bX(am+64)
 vs=_d7(_g(v_scale))
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 au=((b*HKV+aO)*SPLITS+ah)*M+r
 aq=_g(part_m)+Int64(au)*4
 an=_g(part_l)+Int64(au)*4
 I=_g(part_o)+(Int64(au)*BK+4*dg)*4
 F=Float32(_oR)
 ms,ls,os,Z=[],[],[],[]
 for k in cutlass.range_constexpr(K):
  al=const_expr((k+1)*SL<=SPLITS)
  Q=ah+k*SL<SPLITS
  V=Int32(k*SL*M)if al else Int32(cutlass.select_(Q,Int32(k*SL*M),Int32(0)))
  Z.append(V)
  mk=_aB(aq+V*4)
  ms.append(mk if al else Float32(cutlass.select_(Q,mk,F)))
  ls.append(_aB(an+V*4))
  if const_expr(k<E):
   os.append(list(_dm(I+V*(BK*4)))+list(_dm(I+V*(BK*4)+128)))
 for k in cutlass.range_constexpr(E,K):
  az=Int32(cutlass.select_(ms[k]>F,Int32(1),Int32(0)))
  os.append(list(_bp(I+Z[k]*(BK*4),az))+list(_bp(I+Z[k]*(BK*4)+128,az)))
 mx=_f_(ms)
 for O in(8,16):
  if const_expr(O<8*SL):
   mx=cute.arch.fmax(mx,_f(mx,Int32(O)))
 aZ=ae>>5
 aW=ae&31
 Y=[Float32(0.0)]*8
 N=Float32(0.0)
 aA=Float32(0.0)
 for k in cutlass.range_constexpr(K):
  ap=ms[k]>F
  w=_ay(cute.arch.fmax(ms[k]-mx,F))
  N=N+w*Float32(cutlass.select_(ap,ls[k],aA))
  for i in cutlass.range_constexpr(8):
   Y[i]=Y[i]+w*Float32(cutlass.select_(ap,os[k][i],aA))
 for O in(8,16):
  if const_expr(O<8*SL):
   N=N+_f(N,Int32(O))
   for i in cutlass.range_constexpr(8):
    Y[i]=Y[i]+_f(Y[i],Int32(O))
 aN=vs*_dK(N)
 o=[_a9(Y[i]*aN)for i in range(8)]
 ss=o[0]*o[0]
 for i in cutlass.range_constexpr(1,8):
  ss=cute.math.fma(o[i],o[i],ss)
 for O in(4,2,1):
  ss=ss+_f(ss,Int32(O))
 aL=_bf(cute.math.fma(ss,1.0/BK,_at))
 g=list(_t(aD[0]))+list(_t(aD[1]))+list(_t(aE[0]))+list(_t(aE[1]))
 y=[(o[i]*aL)*_bG(g[i])for i in range(8)]
 ay=ah==0
 if ay:
  aC=_g(out)+(Int64(ax)*BK+4*dg)*2
  _al(aC,_v(y[0],y[1]),_v(y[2],y[3]))
  _al(aC+64,_v(y[4],y[5]),_v(y[6],y[7]))
@cute.jit
def _yG(part_o:cute.Tensor,part_m:cute.Tensor,part_l:cute.Tensor,qkv:cute.Tensor,v_scale:cute.Tensor,out:cute.Tensor,stream,SPLITS:cutlass.Constexpr,L:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SL:cutlass.Constexpr,NW:cutlass.Constexpr,E:cutlass.Constexpr):
 N=4*NW//SL
 I=0
 F=dict(min_blocks_per_mp=_k,preferred_smem_carveout=100)
 _yF(part_o,part_m,part_l,qkv,v_scale,out,SPLITS,L,HQ,HKV,SL,NW,E).launch(grid=(out.shape[0]*(L*HQ//N),1,1),block=(32*NW,1,1),smem=I,stream=stream,use_pdl=True,**F)
_gH={}
def _Bw(SPLITS,L,HQ,HKV,cfg=None):
 F,N,E=cfg or _pE(SPLITS)
 assert F&(F-1)==0 and(F<=4 or F==4*N)and(4*N//F)<=HQ and HQ%(4*N//F)==0,(F,N,HQ)
 O=(SPLITS,L,HQ,HKV,F,N,E)
 if O not in _gH:
  G=HQ//HKV
  B=cute.sym_int()
  po=cute.runtime.make_fake_tensor(Float32,(B,HKV,SPLITS,L*G,BK),stride=(HKV*SPLITS*L*G*BK,SPLITS*L*G*BK,L*G*BK,BK,1),assumed_align=16)
  V=[cute.runtime.make_fake_tensor(Float32,(B,HKV,SPLITS,L*G),stride=(HKV*SPLITS*L*G,SPLITS*L*G,L*G,1),assumed_align=16)for _ in range(2)]
  I=(2*HQ+2*HKV)*BK
  Z=cute.runtime.make_fake_tensor(BFloat16,(cute.sym_int(),I),stride=(I,1),assumed_align=16)
  vs=cute.runtime.make_fake_tensor(Float32,(),stride=(),assumed_align=4)
  Y=cute.runtime.make_fake_tensor(BFloat16,(B,L,HQ*BK),stride=(L*HQ*BK,HQ*BK,1),assumed_align=16)
  _gH[O]=cute.compile(_yG,po,V[0],V[1],Z,vs,Y,cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),SPLITS,L,HQ,HKV,F,N,E,options="--enable-tvm-ffi")
 return _gH[O]
_qK=math.log2(math.e)
def _zS(L,window,splits,chunk,attend,covers):
 hq,hkv,d=_ab
 prep=_Bx(hq,hkv,0)
 combine=_Bw(splits,L,hq,hkv)
 def plan(data):
  F=data["config"]
  ah=window+L-1 if window else data["page_table"].shape[1]*F["page_size"]
  if((F["num_q_heads"],F["num_kv_heads"],F["head_dim"])!=_ab or F["page_size"]!=1 or F["window"]!=window or bool(F["rope_theta"])!=bool(window)or not covers(ah)):
   return _bk(data)
  V=F["batch"]
  ae=V*L
  N=data["qkv"].contiguous().view(ae,-1)
  O=data["k_cache"].view(torch.uint8).view(-1,hkv*d)
  Q=data["v_cache"].view(torch.uint8).view(-1,hkv*d)
  qf=torch.empty((ae,hq,d),dtype=torch.float16,device=N.device)
  prep(N,data["positions"],data["cache_loc"],data["k_scale"].view(1),data["v_scale"].view(1),O,Q,qf,float(F["rope_theta"]))
  I=torch.empty((V,hkv,splits,L*hq//hkv,d),dtype=torch.float32,device=N.device)
  Z=torch.empty(I.shape[:4],dtype=torch.float32,device=N.device)
  Y=torch.empty(I.shape[:4],dtype=torch.float32,device=N.device)
  attend(qf,O,Q,data["page_table"],data["cache_seqlens"],data["k_scale"],I,Z,Y,F["sm_scale"]*F["qk_scale_factor"]*_qK)
  ag=torch.empty((V,L,hq*d),dtype=torch.bfloat16,device=N.device)
  combine(I,Z,Y,N,data["v_scale"],ag)
  return ag
 return plan
def _Cs(L,window,cfg,width):
 assert L==8,"attn_verify serves verify blocks only"
 hq,hkv,_=_ab
 def chain(batch):
  splits,chunk,_=_tg(dict(cfg,batch=batch),width)
  return _zS(L,window,splits,chunk,_Bv(window,1,hq,hkv,splits,chunk),lambda span:splits*chunk>=span)
 F=cfg["batch"]
 I=_fK(F,False,L)
 sizes=sorted({I,F}|{1<<k for k in range(I.bit_length(),F.bit_length())})
 sized=[(b,chain(b))for b in sizes]
 def plan(data):
  F=data["config"]["batch"]
  return[p for b,p in sized if b<=F or b==sizes[0]][-1](data)
 return plan
_rj=(8,0,16,86008)
def _Cr():
 I,F,N,O=_rj
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _Cs(I,F,Q,O)
_eY=BK//_a
_sD=_aE("mul")
_sC=_aE("add")
@cute.kernel
def _yY(qkv:cute.Tensor,positions:cute.Tensor,cache_loc:cute.Tensor,k_scale:cute.Tensor,v_scale:cute.Tensor,k_cache:cute.Tensor,v_cache:cute.Tensor,qf:cute.Tensor,theta:Float32,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,ROPE:cutlass.Constexpr,PLANT:cutlass.Constexpr):
 _H()
 cute.arch.griddepcontrol_wait()
 F,_,_=cute.arch.thread_idx()
 aj,_,_=cute.arch.block_idx()
 cute.arch.griddepcontrol_launch_dependents()
 Y=(2*HQ+2*HKV)*BK
 ap=F%32
 Q=F//_eY
 c=F%_eY
 I=Int64(aj)
 w=_dV(_g(qkv)+(I*Y+Int64(F*_a))*2)
 ae=_cr(_g(cache_loc)+I*8)*(HKV*BK)
 ks=_bo(_g(k_scale))
 vs=_bo(_g(v_scale))
 x=[]
 for i in cutlass.range_constexpr(4):
  lo,hi=_bc(w[i])
  x+=[lo,hi]
 V=(x[0]*x[0]+x[1]*x[1])+(x[2]*x[2]+x[3]*x[3])+((x[4]*x[4]+x[5]*x[5])+(x[6]*x[6]+x[7]*x[7]))
 for m in cutlass.range_constexpr(3):
  V=V+_f(V,Int32(_eY>>(m+1)))
 r=_bf(_sC(V*Float32(1.0/BK),Float32(_at)))
 n=[_sD(v,r)for v in x]
 y=n
 ag=n if cutlass.const_expr(PLANT=="key_norope")else y
 if Q<HQ:
  _px(_g(qf)+(I*(HQ*BK)+Int64(F*_a))*2,_aQ(y[0],y[1]),_aQ(y[2],y[3]),_aQ(y[4],y[5]),_aQ(y[6],y[7]))
 else:
  if Q<HQ+HKV:
   rk=_bm(ks)
   q=[_b_(v,ks,rk)for v in ag]
   _al(_g(k_cache)+ae+Int64((Q-HQ)*BK+c*_a),_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7]))
  else:
   rv=_bm(vs)
   q=[_b_(v,vs,rv)for v in x]
   _al(_g(v_cache)+ae+Int64((Q-HQ-HKV)*BK+c*_a),_O(q[0],q[1],q[2],q[3]),_O(q[4],q[5],q[6],q[7]))
@cute.jit
def _yZ(qkv:cute.Tensor,positions:cute.Tensor,cache_loc:cute.Tensor,k_scale:cute.Tensor,v_scale:cute.Tensor,k_cache:cute.Tensor,v_cache:cute.Tensor,qf:cute.Tensor,theta:Float32,stream,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,ROPE:cutlass.Constexpr,PLANT:cutlass.Constexpr):
 _yY(qkv,positions,cache_loc,k_scale,v_scale,k_cache,v_cache,qf,theta,HQ,HKV,ROPE,PLANT).launch(use_pdl=True,grid=(qkv.shape[0],1,1),block=((HQ+2*HKV)*_eY,1,1),stream=stream)
_gM={}
def _BI(HQ,HKV,ROPE,PLANT=None):
 I=(HQ,HKV,ROPE,PLANT)
 if I not in _gM:
  F=(HQ+2*HKV)*_eY
  assert F%32==0 and F<=1024,I
  assert ROPE in(0,1)and PLANT in _lI,I
  t,O=cute.sym_int(),cute.sym_int()
  N=(2*HQ+2*HKV)*BK
  def fake(dtype,shape,stride):
   return cute.runtime.make_fake_tensor(dtype,shape,stride=stride,assumed_align=16)
  _gM[I]=cute.compile(_yZ,fake(BFloat16,(t,N),(N,1)),fake(Int64,(t,),(1,)),fake(Int64,(t,),(1,)),fake(Float32,(1,),(1,)),fake(Float32,(1,),(1,)),fake(Uint8,(O,HKV*BK),(HKV*BK,1)),fake(Uint8,(O,HKV*BK),(HKV*BK,1)),fake(Float16,(t,HQ,BK),(HQ*BK,BK,1)),Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),HQ,HKV,ROPE,PLANT,options="--enable-tvm-ffi")
 return _gM[I]
_bN=_a*_a
_v32f_av_Cfg=collections.namedtuple("_v32f_av_Cfg","NS LA RB OCC PREG CREG LREG")
_eq=_v32f_av_Cfg(NS=4,LA=3,RB=8,OCC=2,PREG=32,CREG=104,LREG=80)
_oX=1.0/256
_jZ=float("-inf")
_je=1<<24
_h3=None
_aK=_eq.OCC
_nQ=384*_aK
_qT,_qS,_z9=32,104,80
_jf={}
assert BK in(64,128)
assert _aK==2,"_v32f_av_schedule computes two virtual CTAs"
assert _eq.RB>=_eq.LA+1+_eq.NS,"dynamic key ring distance"
def _dF(window):
 return _eq
def _mr(C):
 return _aK*(2*C.NS*BK*_c+2*_b*_I*BK+2*_bN*BK+C.RB*BK*4+2*C.NS*8+_V*4+8*_e*4+C.RB*4)+1024
def _tm(cfg,page_table_width):
 Q=cfg["window"]
 V,F=cfg["batch"],cfg["num_kv_heads"]//2
 N=_ad*_dF(Q).OCC//F
 O=max(1,N//V)
 I=(11*O+9)//10+1
 return I,-(-(-(-_je//I))//BK)*BK,(N,1,F)
def _wN(window,splits,chunk):
 return window==0 and splits*chunk>=_je
@cute.jit
def _ff(ring:Int32,pt_row:Int64,i:Int32,key0:Int32,n:Int32,tid:Int32,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 if tid<BK:
  F=key0+tid
  N=Int32(F<n)
  I=F
  _dN(ring+((i&(_dF(WINDOW).RB-1))*BK+tid)*4,pt_row+Int64(I*N)*4,N*4)
@cute.jit
def _pU(kbase:Int32,vbase:Int32,ring:Int32,kc:Int64,vc:Int64,i:Int32,key0:Int32,n:Int32,tid:Int32,pair:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 ch=tid&7
 F=tid>>3
 C=_dF(WINDOW)
 I=(i%C.NS)*(BK*_c)+F*_c+((ch^(F&7))<<4)
 N=_hQ()
 Y=ring+(i&(C.RB-1))*(BK*4)
 V=[_n(Y+(F+16*u)*4)for u in range(BK//16)]
 for u in cutlass.range_constexpr(BK//16):
  kk=F+16*u
  ag=key0+kk
  ah=V[u]
  Q=Int32(ag<n)
  O=Int64(ah*Q)*(HKV*BK)+pair*_c+ch*16
  _bH(kbase+I+u*16*_c,kc+O,Q*16,N)
  _bH(vbase+I+u*16*_c,vc+O,Q*16,N)
@cute.jit
def _lm(mClaim:cute.Tensor,dk:Int32,j:Int32,live:Int32,pend:Int32,dyn:Int32,key0:Int32,ncl:Int32,bl:Int32,tid:Int32,bar:Int32):
 I=dk+(j&(_eq.RB-1))*4
 if tid==0:
  N=Int32(-1)
  if live!=0:
   F=mClaim.iterator.toint()+Int64(bl)*4
   k=pend
   if k<0:
    k=_bF(F,Int32(1))
   pend=Int32(-1)
   if k<dyn:
    N=key0+k*BK
    pend=_bF(F,Int32(1))
   if k==dyn+ncl-1:
    _aU(F,Int32(0))
  _x(I,N)
 _M(bar,Int32(128))
 return _n(I),pend
@cute.jit
def _wP(mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mClaim:cute.Tensor,ring:Int32,kbase:Int32,vbase:Int32,full:Int32,empty:Int32,dk:Int32,tid:Int32,pair:Int32,b0:Int32,k0:Int32,n0:Int32,ntiles:Int32,dyn:Int32,key0d:Int32,ncl:Int32,bl:Int32,nl:Int32,dpool:Int32,bar:Int32,HKV:cutlass.Constexpr,P:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 C=_dF(WINDOW)
 pt=mPT.iterator.toint()
 V=Int64(mPT.shape[1])*4
 Y,Z,ne=b0,k0,n0
 for u in cutlass.range_constexpr(C.LA):
  if u<ntiles:
   _ff(ring,pt+Int64(Y)*V,Int32(u),Z,ne,tid,P,WINDOW)
   Y,Z,ne=_f9(mLen,Y,Z,ne,dpool,WINDOW)
 cute.arch.griddepcontrol_wait()
 ah=pt+Int64(bl)*V
 O=dyn
 Q=Int32(-1)
 for u in cutlass.range_constexpr(C.LA):
  if dyn!=0:
   if u>=ntiles:
    F,Q=_lm(mClaim,dk,Int32(u),O,Q,dyn,key0d,ncl,bl,tid,bar)
    O=Int32(F>=0)
    if F>=0:
     _ff(ring,ah,Int32(u),F,nl,tid,P,WINDOW)
 _a4()
 _M(Int32(1),Int32(128*_aK))
 kc=mK.iterator.toint()
 vc=mV.iterator.toint()
 bg,kg,ng=b0,k0,n0
 for i in cutlass.range(ntiles,unroll=1):
  if i+C.LA<ntiles:
   _ff(ring,pt+Int64(Y)*V,i+C.LA,Z,ne,tid,P,WINDOW)
   Y,Z,ne=_f9(mLen,Y,Z,ne,dpool,WINDOW)
  elif dyn!=0:
   F,Q=_lm(mClaim,dk,i+C.LA,O,Q,dyn,key0d,ncl,bl,tid,bar)
   O=Int32(F>=0)
   if F>=0:
    _ff(ring,ah,i+C.LA,F,nl,tid,P,WINDOW)
  if i>=C.LA:
   _h(full+((i-C.LA)%C.NS)*8,((i-C.LA)//C.NS)&1)
  if i>=C.NS:
   _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
  _pU(kbase,vbase,ring,kc,vc,i,kg,ng,tid,pair,HKV,P,WINDOW)
  _Y(full+(i%C.NS)*8)
  bg,kg,ng=_f9(mLen,bg,kg,ng,dpool,WINDOW)
 if dyn!=0:
  i=ntiles
  F=_n(dk+(i&(C.RB-1))*4)
  while F>=0:
   ag,Q=_lm(mClaim,dk,i+C.LA,O,Q,dyn,key0d,ncl,bl,tid,bar)
   O=Int32(ag>=0)
   if ag>=0:
    _ff(ring,ah,i+C.LA,ag,nl,tid,P,WINDOW)
   if i>=C.LA:
    _h(full+((i-C.LA)%C.NS)*8,((i-C.LA)//C.NS)&1)
   if i>=C.NS:
    _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
   _pU(kbase,vbase,ring,kc,vc,i,F,nl,tid,pair,HKV,P,WINDOW)
   if tid==0:
    _eK(full+(i%C.NS)*8)
    _J(full+(i%C.NS)*8)
   else:
    _Y(full+(i%C.NS)*8)
   i=i+1
   F=_n(dk+(i&(C.RB-1))*4)
  if i>=C.NS:
   _h(empty+(i%C.NS)*8,((i//C.NS)+1)&1)
  _J(full+(i%C.NS)*8)
@cute.jit
def _rP(tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,acc_S:cute.Tensor,acc_O:cute.Tensor,tOrP:cute.Tensor,tSrQ:cute.Tensor,tSrK:cute.Tensor,tOrVt:cute.Tensor,mrun:cute.Tensor,alpha:cute.Tensor,c:Float32,vbase:Int32,vt_head:Int32,full:Int32,empty:Int32,bar:Int32,h:Int32,w:Int32,lane:Int32,t:Int32,g:Int32,kt:Int32,seq:Int32,kend:Int32,MASK:cutlass.Constexpr,WINDOW:cutlass.Constexpr):
 C=_dF(WINDOW)
 s=g%C.NS
 _h(full+s*8,(g//C.NS)&1)
 _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
 _ba(vbase+s*(BK*_c),vt_head+(g&1)*(_I*BK),h,w,lane)
 _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,_b*h+((g-1)&1))
 warpgroup.wait_group(1)
 if lane==0:
  _J(empty+s*8)
 if const_expr(MASK):
  if _dA(kt,seq,kend,WINDOW)!=0:
   _ft(acc_S,kt,t,w,seq,kend,WINDOW)
 _bt(acc_S,mrun,alpha,c)
 warpgroup.wait_group(0)
 _j()
 _M(bar,Int32(128))
 if _aC(cutlass.min(alpha[0],alpha[1]))!=0:
  _cP(acc_O,alpha)
 _bn(acc_S,tOrP)
@cute.jit
def _Aa(tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,acc_S:cute.Tensor,acc_O:cute.Tensor,tOrP:cute.Tensor,tSrQ:cute.Tensor,tSrK:cute.Tensor,tOrVt:cute.Tensor,mrun:cute.Tensor,alpha:cute.Tensor,c:Float32,vbase:Int32,vt_head:Int32,full:Int32,empty:Int32,bar:Int32,h:Int32,w:Int32,lane:Int32,t:Int32,gi0:Int32,ntiles:Int32,kt0:Int32,seq:Int32,kend:Int32,dyn:Int32,dk:Int32,WINDOW:cutlass.Constexpr):
 C=_dF(WINDOW)
 Q=gi0%C.NS
 _h(full+Q*8,(gi0//C.NS)&1)
 _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,Q)
 _ba(vbase+Q*(BK*_c),vt_head+(gi0&1)*(_I*BK),h,w,lane)
 _j()
 warpgroup.wait_group(0)
 if lane==0:
  _J(empty+Q*8)
 if _dA(kt0,seq,kend,WINDOW)!=0:
  _ft(acc_S,kt0,t,w,seq,kend,WINDOW)
 _bt(acc_S,mrun,alpha,c)
 _M(bar,Int32(128))
 _bn(acc_S,tOrP)
 F=kt0
 I=cutlass.min(cutlass.max((cutlass.max(seq+1-BK-kt0,Int32(-BK))+BK)//BK-1,Int32(0)),ntiles-1)
 for g in cutlass.range(gi0+1,gi0+1+I,unroll=1):
  F=F+BK
  _rP(tiled_mma_qk,tiled_mma_pv,acc_S,acc_O,tOrP,tSrQ,tSrK,tOrVt,mrun,alpha,c,vbase,vt_head,full,empty,bar,h,w,lane,t,g,F,seq,kend,False,WINDOW)
 for g in cutlass.range(gi0+1+I,gi0+ntiles,unroll=1):
  F=F+BK
  _rP(tiled_mma_qk,tiled_mma_pv,acc_S,acc_O,tOrP,tSrQ,tSrK,tOrVt,mrun,alpha,c,vbase,vt_head,full,empty,bar,h,w,lane,t,g,F,seq,kend,True,WINDOW)
 V=gi0+ntiles-1
 if dyn!=0:
  g=gi0+ntiles
  _h(full+(g%C.NS)*8,(g//C.NS)&1)
  F=_n(dk+(g&(C.RB-1))*4)
  while F>=0:
   s=g%C.NS
   _cF(tiled_mma_qk,acc_S,tSrQ,tSrK,h,s)
   _ba(vbase+s*(BK*_c),vt_head+(g&1)*(_I*BK),h,w,lane)
   _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,_b*h+((g-1)&1))
   warpgroup.wait_group(1)
   if lane==0:
    _J(empty+s*8)
   if _dA(F,seq,kend,WINDOW)!=0:
    _ft(acc_S,F,t,w,seq,kend,WINDOW)
   _bt(acc_S,mrun,alpha,c)
   warpgroup.wait_group(0)
   _j()
   _M(bar,Int32(128))
   if _aC(cutlass.min(alpha[0],alpha[1]))!=0:
    _cP(acc_O,alpha)
   _bn(acc_S,tOrP)
   g=g+1
   _h(full+(g%C.NS)*8,(g//C.NS)&1)
   F=_n(dk+(g&(C.RB-1))*4)
  V=g-1
 _cS(tiled_mma_pv,acc_O,tOrP,tOrVt,_b*h+(V&1))
 warpgroup.wait_group(0)
@cute.jit
def _z_(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,acc_O:cute.Tensor,mrun:cute.Tensor,b:Int32,kvh:Int32,slot:Int32,w:Int32,g:Int32,t:Int32,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 O=((b*HKV+kvh)*SPLITS+slot)*_bN+16*w+g
 I=Float32(_oX)
 for N in cutlass.range_constexpr(2):
  F=O+8*N
  V=mO.iterator.toint()+Int64(F)*(BK*4)+t*16
  for Q in cutlass.range_constexpr(4):
   e=2*N+8*Q
   _bx(V+Q*64,acc_O[e]*I,acc_O[e+4]*I,acc_O[e+1]*I,acc_O[e+5]*I)
  if t==0:
   _bw(mM.iterator.toint()+Int64(F)*4,mrun[N])
   _bw(mL.iterator.toint()+Int64(F)*4,acc_O[2*N+32]*I)
@cute.jit
def _va(mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,b:Int32,pair:Int32,slot:Int32,tid:Int32,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 F=((b*HKV+pair*2)*SPLITS+slot)*_bN
 if tid<2*_bN:
  I=F+(tid>>6)*(SPLITS*_bN)+(tid&(_bN-1))
  _bw(mM.iterator.toint()+Int64(I)*4,Float32(_jZ))
@cute.jit
def _wO(mQ:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,scale_log2:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK:cute.Tensor,sVt:cute.Tensor,sQ:cute.Tensor,vbase:Int32,vtbase:Int32,full:Int32,empty:Int32,rec:Int32,seg:Int32,dk:Int32,tid:Int32,h:Int32,v:Int32,pair:Int32,WINDOW:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 tw=tid-128*(h+1)
 an=pair*2+h
 I=tiled_mma_qk.get_slice(tw)
 F=tiled_mma_pv.get_slice(tw)
 au=I.make_fragment_B(I.partition_B(sK))
 aw=I.make_fragment_A(I.partition_A(sQ))
 al=F.make_fragment_B(F.partition_B(sVt))
 aq=F.make_fragment_A(F.partition_shape_A((_bN,BK)))
 ag=cute.make_rmem_tensor(I.partition_shape_C((_bN,BK)),Float32)
 N=cute.make_rmem_tensor(F.partition_shape_C((_bN,_I)),Float32)
 O=cute.make_rmem_tensor((2,),Float32)
 ah=cute.make_rmem_tensor((2,),Float32)
 c=scale_log2*_aB(mKs.iterator.toint())
 cute.arch.griddepcontrol_wait()
 am=Int32(2)+2*v+h
 ak=sQ.iterator.toint()+h*(_bN*BK)
 Q=vtbase+h*(_b*_I*BK)
 _x(seg,_n(rec))
 _x(seg+4,Int32(0))
 _x(seg+8,_n(rec+4))
 _x(seg+12,_n(rec+20))
 while _n(seg+4)<_n(rec+16):
  b=_n(seg)
  gi=_n(seg+4)
  kt=_n(seg+8)
  n=_n(rec+8)
  V=_n(rec+12)
  Y=_n(rec+16)
  if const_expr(WINDOW==0):
   n=_aw(mLen.iterator.toint()+Int64(b)*4)
   V=n
   sb=_de(n,_n(rec+44))
   Y=cutlass.min(Y-gi,(sb+BK-1)//BK-kt//BK)
  _x(seg+4,gi+Y)
  aC=_hD()&127
  for u in cutlass.range_constexpr(_bN*BK//8//128):
   i=u*128+aC
   r=i>>3
   cq=i&7
   aA=mQ.iterator.toint()+((Int64(b*_a+(r>>3))*HQ+an*_a+(r&7))*BK+8*cq)*2
   x0,x1,x2,x3=_iZ(aA)
   _dv(ak+r*BK+(((cq>>1)^((r>>1)&3))<<4)+(cq&1)*8,_a8(x0,x1),_a8(x2,x3))
  _j()
  _M(am,Int32(128))
  for i in cutlass.range_constexpr(cute.size(N)):
   N[i]=Float32(0.0)
  for v1 in cutlass.range_constexpr(2):
   O[v1]=Float32(_jZ)
  ae=_hD()&127
  ay=_n(rec+24)*Int32(gi+Y>=_n(rec+16))
  _Aa(tiled_mma_qk,tiled_mma_pv,ag,N,aq,aw,au,al,O,ah,c,vbase,Q,full,empty,am,h,ae>>5,ae&31,ae&3,gi,Y,kt,n-_a,V,ay,dk,WINDOW)
  b=_n(seg)
  Z=_hD()&127
  _z_(mO,mM,mL,N,O,b,an,_n(seg+12),Z>>5,(Z>>2)&7,Z&3,HKV,SPLITS)
  _x(seg,b+1)
  _x(seg+8,Int32(0))
  _x(seg+12,Int32(0))
@cute.jit
def _v32f_av_schedule(mLen:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,cta0:Int32,tid:Int32,pair:Int32,CTAS:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr):
 B=mLen.shape[0]
 am=mLen.iterator.toint()
 Z=tid&31
 ak=(B+31)//32
 aQ=_aw(am+Int64(cutlass.min(Z,B-1))*4)
 O,ah,an=Int32(0),Int32(0),Int32(1<<30)
 for r in cutlass.range(ak,unroll=1):
  i=r*32+Z
  ln=aQ
  if r>0:
   ln=_aw(am+Int64(cutlass.min(i,B-1))*4)
  tl=(ln+BK-1)//BK*Int32(i<B)
  tm=tl
  tn=tl+Int32(1<<30)*Int32(i>=B)
  for d in cutlass.range_constexpr(5):
   tl=tl+_b8(tl,Int32(1<<d))
   tm=cutlass.max(tm,_b8(tm,Int32(1<<d)))
   tn=cutlass.min(tn,_b8(tn,Int32(1<<d)))
  O=O+tl
  ah=cutlass.max(ah,tm)
  an=cutlass.min(an,tn)
 ap=max(SPLITS-1,1)
 W0=cutlass.max((O+CTAS-1)//CTAS,(ah+ap-1)//ap)
 D=Int32(_aP*CTAS)//B
 D=D*Int32(B<=_a2)*Int32(an-D>=W0)
 W=cutlass.max((O-B*D+CTAS-1)//CTAS,(ah-D+ap-1)//ap)
 ag=O-B*D
 V=cta0*W
 Y=V+W
 ay=cutlass.max(cutlass.min(V+W,ag)-V,Int32(0))
 az=cutlass.max(cutlass.min(Y+W,ag)-Y,Int32(0))
 ea=V+ay-1
 eb=Y+az-1
 aG,aw,na,aH,ax,nb,aU=Int32(0),Int32(0),Int32(0),Int32(0),Int32(0),Int32(0),Int32(0)
 aI,aM,aO,aK,aS=Int32(0),Int32(0),Int32(0),Int32(0),Int32(0)
 aJ,aN,aP,aL,aT=Int32(0),Int32(0),Int32(0),Int32(0),Int32(0)
 for r in cutlass.range(ak,unroll=1):
  i=r*32+Z
  ln=aQ
  if r>0:
   ln=_aw(am+Int64(cutlass.min(i,B-1))*4)
  tl=(ln+BK-1)//BK*Int32(i<B)
  dl=D*Int32(i<B)
  st=tl-dl
  I=st
  for d in cutlass.range_constexpr(5):
   I=I+_d8(I,Int32(1<<d))*Int32(Z>=(1<<d))
  I=I+aU
  N=I-st
  if tid<32:
   aR=I//W-N//W+Int32(I==ag)*Int32(ag%W!=0)
   ha=_aL(Int32(i<B)&Int32(N<=V)&Int32(V<I))
   if ha!=0:
    F=_bZ((ha&(Int32(0)-ha))-1)
    aG=r*32+F
    aw=_K(N,F)
    na=_K(ln,F)
   hb=_aL(Int32(i<B)&Int32(N<=Y)&Int32(Y<I))
   if hb!=0:
    F=_bZ((hb&(Int32(0)-hb))-1)
    aH=r*32+F
    ax=_K(N,F)
    nb=_K(ln,F)
   la=_aL(Int32(i<B)&Int32(ay>0)&Int32(N<=ea)&Int32(ea<I))
   if la!=0:
    F=_bZ((la&(Int32(0)-la))-1)
    aI=r*32+F
    aM=_K(dl,F)
    aO=_K(st,F)*BK
    aK=_K(aR,F)
    aS=_K(ln,F)
   lb=_aL(Int32(i<B)&Int32(az>0)&Int32(N<=eb)&Int32(eb<I))
   if lb!=0:
    F=_bZ((lb&(Int32(0)-lb))-1)
    aJ=r*32+F
    aN=_K(dl,F)
    aP=_K(st,F)*BK
    aL=_K(aR,F)
    aT=_K(ln,F)
  aC=(I-1)//W-N//W
  for v in cutlass.range_constexpr(_aK):
   sl=(cta0+v-(i*SPLITS)%CTAS+CTAS)%CTAS
   Q=_aL(Int32(i<B)&Int32(sl<SPLITS)&Int32(sl>aC))
   while Q!=0:
    F=_bZ((Q&(Int32(0)-Q))-1)
    _va(mO,mM,mL,r*32+F,pair,_K(sl,F),tid,HKV,SPLITS)
    Q=Q&(Q-1)
  aU=_K(I,Int32(31))
 return((aG,V-aw,ay,cta0-aw//W,na,aM,aO,aK,aI,aS,D),(aH,Y-ax,az,cta0+1-ax//W,nb,aN,aP,aL,aJ,aT,D))
@cute.kernel
def _yU(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mClaim:cute.Tensor,scale_log2:Float32,tiled_mma_qk:cute.TiledMma,tiled_mma_pv:cute.TiledMma,sK_layout:cute.ComposedLayout,sVt_layout:cute.ComposedLayout,sQ_layout:cute.ComposedLayout,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 assert WINDOW==0,"the balanced family serves full layers"
 C=_dF(WINDOW)
 KS=C.NS*BK*_c
 aq=2*_b*_I*BK
 QS=2*_bN*BK
 BS=2*C.NS*8
 I,_,_=cute.arch.thread_idx()
 aD,_,ag=cute.arch.block_idx()
 cute.arch.griddepcontrol_launch_dependents()
 F=cutlass.memory.SmemAllocator()
 aj=F.allocate_array(Uint8,num_elems=_aK*KS,byte_alignment=1024)
 am=F.allocate_array(Uint8,num_elems=_aK*KS,byte_alignment=1024)
 Z=F.allocate_array(Uint8,num_elems=_aK*aq,byte_alignment=1024)
 ax=F.allocate_array(Uint8,num_elems=_aK*QS,byte_alignment=1024)
 az=F.allocate_array(Int32,num_elems=_aK*C.RB*BK,byte_alignment=16).toint()
 N=F.allocate_array(cutlass.Int64,num_elems=_aK*2*C.NS,byte_alignment=8).toint()
 au=F.allocate_array(Int32,num_elems=_aK*_V,byte_alignment=16).toint()
 aA=F.allocate_array(Int32,num_elems=_aK*8*_e,byte_alignment=16).toint()
 ay=F.allocate_array(Int32,num_elems=_aK*C.RB,byte_alignment=16).toint()
 aw=_v32f_av_schedule(mLen,mO,mM,mL,aD*_aK,I,ag,_ad*C.OCC//(HKV//2),HKV,SPLITS)
 Q=Int32(0)
 for v in cutlass.range_constexpr(_aK):
  b,t0,nt,aB,n,dl,kl,cl,bl,nl,ah=aw[v]
  Q=Q+nt
  if I==0:
   r=au+v*(_V*4)
   _x(r,b)
   _x(r+4,t0*BK)
   _x(r+8,n)
   _x(r+12,_de(n,ah))
   _x(r+16,nt)
   _x(r+20,aB)
   _x(r+24,dl)
   _x(r+28,kl)
   _x(r+32,cl)
   _x(r+36,bl)
   _x(r+40,nl)
   _x(r+44,ah)
 if Q>0:
  if I==0:
   for s in cutlass.range_constexpr(_aK*C.NS):
    _L(N+(s//C.NS)*BS+(s%C.NS)*8,Int32(128))
    _L(N+(s//C.NS)*BS+(C.NS+s%C.NS)*8,Int32(8))
   _bI()
  ae=Z.toint()
  if I<128:
   ak=8*BK//16
   nb=2*_b*_aK
   for k in cutlass.range_constexpr(-(-nb*ak//128)):
    i=k*128+I
    if i<nb*ak:
     _dP(ae+(i//ak)*(_I*BK)+64*BK+(i%ak)*16,Int32(_e5))
   _j()
  cute.arch.sync_threads()
  O=cute.arch.make_warp_uniform(I//128)
  if O<_aK:
   cute.arch.setmaxregister_decrease(_qT)
   r=au+O*(_V*4)
   _wP(mK,mV,mPT,mLen,mClaim,az+O*(C.RB*BK*4),aj.toint()+O*KS,am.toint()+O*KS,N+O*BS,N+O*BS+C.NS*8,ay+O*(C.RB*4),I-128*O,ag,_n(r),_n(r+4),_n(r+12),_n(r+16),_n(r+24),_n(r+28),_n(r+32),_n(r+36),_n(r+40),_n(r+44),Int32(6)+O,HKV,P,WINDOW)
  else:
   cute.arch.setmaxregister_increase(_qS)
   v=(O-_aK)>>1
   sK=cute.make_tensor(cute.recast_ptr(aj+cute.assume(v*KS,divby=1024),sK_layout.inner,dtype=_u),sK_layout.outer)
   aG=cute.make_tensor(cute.recast_ptr(Z+cute.assume(v*aq,divby=1024),sVt_layout.inner,dtype=_u),sVt_layout.outer)
   sQ=cute.make_tensor(cute.recast_ptr(ax+cute.assume(v*QS,divby=1024),sQ_layout.inner,dtype=_u),sQ_layout.outer)
   aH=aA+(cute.arch.make_warp_uniform(I//32)-4*_aK)*(_e*4)
   _wO(mQ,mLen,mKs,mO,mM,mL,scale_log2,tiled_mma_qk,tiled_mma_pv,sK,aG,sQ,am.toint()+v*KS,ae+v*aq,N+v*BS,N+v*BS+C.NS*8,au+v*(_V*4),aH,ay+v*(C.RB*4),I-128*(_aK-1+2*v),(O-_aK)&1,v,ag,WINDOW,HQ,HKV,SPLITS)
@cute.jit
def _yV(mQ:cute.Tensor,mK:cute.Tensor,mV:cute.Tensor,mPT:cute.Tensor,mLen:cute.Tensor,mKs:cute.Tensor,mO:cute.Tensor,mM:cute.Tensor,mL:cute.Tensor,mClaim:cute.Tensor,scale_log2:Float32,stream,WINDOW:cutlass.Constexpr,P:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SPLITS:cutlass.Constexpr,CHUNK:cutlass.Constexpr):
 C=_dF(WINDOW)
 K=cute.nvgpu.OperandMajorMode.K
 Z=warpgroup.OperandSource.RMEM
 I=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_bN,BK))
 F=sm90_utils.make_trivial_tiled_mma(_u,_u,K,K,Float32,(1,1,1),(_bN,_I),a_source=Z)
 N=warpgroup.SmemLayoutAtomKind
 Q=cute.tile_to_shape(warpgroup.make_smem_layout_atom(N.K_SW128,_u),(BK,_c,C.NS),(0,1,2))
 Y=N.K_SW64
 O=cute.tile_to_shape(warpgroup.make_smem_layout_atom(Y,_u),(_I,BK,2*_b),(0,1,2))
 V=cute.tile_to_shape(warpgroup.make_smem_layout_atom(N.K_SW64,_u),(_bN,BK,2),(0,1,2))
 _yU(mQ,mK,mV,mPT,mLen,mKs,mO,mM,mL,mClaim,scale_log2,I,F,Q,O,V,WINDOW,P,HQ,HKV,SPLITS,CHUNK).launch(grid=(_ad*C.OCC//(HKV//2)//_aK,1,HKV//2),block=(_nQ,1,1),smem=_mr(C),stream=stream,use_pdl=True,min_blocks_per_mp=1,preferred_smem_carveout=100)
def _pT():
 global _h3
 if _h3 is None:
  _h3=torch.zeros(_a2,dtype=torch.int32,device="cuda")
  torch.cuda.synchronize()
 return _h3
def _BG(WINDOW,P,HQ,HKV,SPLITS,CHUNK):
 F=(WINDOW,P,HQ,HKV,SPLITS,CHUNK)
 V=_jf.get(F)
 if V is None:
  assert HQ==_a*HKV and HKV%2==0 and CHUNK%BK==0,F
  C=_dF(WINDOW)
  N=not _wN(WINDOW,SPLITS,CHUNK)
  aj=(_mr)(C)
  assert(1)*(aj+2048)<=228*1024,(F,"smem breaks the stated occupancy")
  assert N or _ad*C.OCC//(HKV//2)%_aK==0,(F,"virtual CTAs per pair")
  assert N or HKV==2,(F,"the balanced family's claim counters serve one kv-head pair")
  M,D=_bN,BK
  ag,ae,I,Q=cute.sym_int(),cute.sym_int(),cute.sym_int(),cute.sym_int()
  O=(I,HKV,SPLITS,M,D)
  Z=[_z(Float16,(ag,HQ,D),(HQ*D,D,1)),_z(Uint8,(ae,HKV*D),(HKV*D,1)),_z(Uint8,(ae,HKV*D),(HKV*D,1)),_z(Int32,(I,Q),(Q,1)),_z(Int32,(I,),(1,)),_z(Float32,(),()),_z(Float32,O,(HKV*SPLITS*M*D,SPLITS*M*D,M*D,D,1)),_z(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1)),_z(Float32,O[:4],(HKV*SPLITS*M,SPLITS*M,M,1))]
  if not N:
   Z.append(_z(Int32,(_a2,),(1,)))
  V=cute.compile(_yV,*Z,Float32(0.0),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),WINDOW,P,HQ,HKV,SPLITS,CHUNK,options="--enable-tvm-ffi --ptxas-options '-O1'")
  if not N:
   V=(lambda f:lambda*a:f(*a[:9],_pT(),a[9]))(V)
  _jf[F]=V
 return V
_oY=float("-inf")
@cute.kernel
def _yW(part_o:cute.Tensor,part_m:cute.Tensor,part_l:cute.Tensor,qkv:cute.Tensor,v_scale:cute.Tensor,out:cute.Tensor,SPLITS:cutlass.Constexpr,L:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SL:cutlass.Constexpr,NW:cutlass.Constexpr,E:cutlass.Constexpr):
 _H()
 G=HQ//HKV
 M=L*G
 W=(2*HQ+2*HKV)*BK
 aM=4*NW//SL
 K=(SPLITS+SL-1)//SL
 ae,_,_=cute.arch.thread_idx()
 aH,_,_=cute.arch.block_idx()
 aF=ae>>3
 dg=ae&7
 ah=aF%SL
 ax=aH*aM+aF//SL
 hq=ax%HQ
 t=ax//HQ
 b=t//L
 r=(t%L)*G+hq%G
 aO=hq//G
 am=_g(qkv)+(Int64(t)*W+(HQ+2*HKV)*BK+hq*BK+4*dg)*2
 aD=_bX(am)
 aE=_bX(am+64)
 vs=_d7(_g(v_scale))
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 au=((b*HKV+aO)*SPLITS+ah)*M+r
 aq=_g(part_m)+Int64(au)*4
 an=_g(part_l)+Int64(au)*4
 I=_g(part_o)+(Int64(au)*BK+4*dg)*4
 F=Float32(_oY)
 ms,ls,os,Z=[],[],[],[]
 for k in cutlass.range_constexpr(K):
  al=const_expr((k+1)*SL<=SPLITS)
  Q=ah+k*SL<SPLITS
  V=Int32(k*SL*M)if al else Int32(cutlass.select_(Q,Int32(k*SL*M),Int32(0)))
  Z.append(V)
  mk=_aB(aq+V*4)
  ms.append(mk if al else Float32(cutlass.select_(Q,mk,F)))
  ls.append(_aB(an+V*4))
  if const_expr(k<E):
   os.append(list(_dm(I+V*(BK*4)))+list(_dm(I+V*(BK*4)+128)))
 for k in cutlass.range_constexpr(E,K):
  az=Int32(cutlass.select_(ms[k]>F,Int32(1),Int32(0)))
  os.append(list(_bp(I+Z[k]*(BK*4),az))+list(_bp(I+Z[k]*(BK*4)+128,az)))
 mx=_f_(ms)
 for O in(8,16):
  if const_expr(O<8*SL):
   mx=cute.arch.fmax(mx,_f(mx,Int32(O)))
 aZ=ae>>5
 aW=ae&31
 Y=[Float32(0.0)]*8
 N=Float32(0.0)
 aA=Float32(0.0)
 for k in cutlass.range_constexpr(K):
  ap=ms[k]>F
  w=_ay(cute.arch.fmax(ms[k]-mx,F))
  N=N+w*Float32(cutlass.select_(ap,ls[k],aA))
  for i in cutlass.range_constexpr(8):
   Y[i]=Y[i]+w*Float32(cutlass.select_(ap,os[k][i],aA))
 for O in(8,16):
  if const_expr(O<8*SL):
   N=N+_f(N,Int32(O))
   for i in cutlass.range_constexpr(8):
    Y[i]=Y[i]+_f(Y[i],Int32(O))
 aN=vs*_dK(N)
 o=[_a9(Y[i]*aN)for i in range(8)]
 ss=o[0]*o[0]
 for i in cutlass.range_constexpr(1,8):
  ss=cute.math.fma(o[i],o[i],ss)
 for O in(4,2,1):
  ss=ss+_f(ss,Int32(O))
 aL=_bf(cute.math.fma(ss,1.0/BK,_at))
 g=list(_t(aD[0]))+list(_t(aD[1]))+list(_t(aE[0]))+list(_t(aE[1]))
 y=[(o[i]*aL)*_bG(g[i])for i in range(8)]
 ay=ah==0
 if ay:
  aC=_g(out)+(Int64(ax)*BK+4*dg)*2
  _al(aC,_v(y[0],y[1]),_v(y[2],y[3]))
  _al(aC+64,_v(y[4],y[5]),_v(y[6],y[7]))
@cute.jit
def _yX(part_o:cute.Tensor,part_m:cute.Tensor,part_l:cute.Tensor,qkv:cute.Tensor,v_scale:cute.Tensor,out:cute.Tensor,stream,SPLITS:cutlass.Constexpr,L:cutlass.Constexpr,HQ:cutlass.Constexpr,HKV:cutlass.Constexpr,SL:cutlass.Constexpr,NW:cutlass.Constexpr,E:cutlass.Constexpr):
 N=4*NW//SL
 I=0
 F=dict(min_blocks_per_mp=_k,preferred_smem_carveout=100)
 _yW(part_o,part_m,part_l,qkv,v_scale,out,SPLITS,L,HQ,HKV,SL,NW,E).launch(grid=(out.shape[0]*(L*HQ//N),1,1),block=(32*NW,1,1),smem=I,stream=stream,use_pdl=True,**F)
_gL={}
def _BH(SPLITS,L,HQ,HKV,cfg=None):
 F,N,E=cfg or _pE(SPLITS)
 assert F&(F-1)==0 and(F<=4 or F==4*N)and(4*N//F)<=HQ and HQ%(4*N//F)==0,(F,N,HQ)
 O=(SPLITS,L,HQ,HKV,F,N,E)
 if O not in _gL:
  G=HQ//HKV
  B=cute.sym_int()
  po=cute.runtime.make_fake_tensor(Float32,(B,HKV,SPLITS,L*G,BK),stride=(HKV*SPLITS*L*G*BK,SPLITS*L*G*BK,L*G*BK,BK,1),assumed_align=16)
  V=[cute.runtime.make_fake_tensor(Float32,(B,HKV,SPLITS,L*G),stride=(HKV*SPLITS*L*G,SPLITS*L*G,L*G,1),assumed_align=16)for _ in range(2)]
  I=(2*HQ+2*HKV)*BK
  Z=cute.runtime.make_fake_tensor(BFloat16,(cute.sym_int(),I),stride=(I,1),assumed_align=16)
  vs=cute.runtime.make_fake_tensor(Float32,(),stride=(),assumed_align=4)
  Y=cute.runtime.make_fake_tensor(BFloat16,(B,L,HQ*BK),stride=(L*HQ*BK,HQ*BK,1),assumed_align=16)
  _gL[O]=cute.compile(_yX,po,V[0],V[1],Z,vs,Y,cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),SPLITS,L,HQ,HKV,F,N,E,options="--enable-tvm-ffi")
 return _gL[O]
_qU=math.log2(math.e)
def _Ab(L,window,splits,chunk,attend,covers):
 hq,hkv,d=_ab
 prep=_BI(hq,hkv,0)
 combine=_BH(splits,L,hq,hkv)
 def plan(data):
  F=data["config"]
  ah=window+L-1 if window else data["page_table"].shape[1]*F["page_size"]
  if((F["num_q_heads"],F["num_kv_heads"],F["head_dim"])!=_ab or F["page_size"]!=1 or F["window"]!=window or bool(F["rope_theta"])!=bool(window)or not covers(ah)):
   return _bk(data)
  V=F["batch"]
  ae=V*L
  N=data["qkv"].contiguous().view(ae,-1)
  O=data["k_cache"].view(torch.uint8).view(-1,hkv*d)
  Q=data["v_cache"].view(torch.uint8).view(-1,hkv*d)
  qf=torch.empty((ae,hq,d),dtype=torch.float16,device=N.device)
  prep(N,data["positions"],data["cache_loc"],data["k_scale"].view(1),data["v_scale"].view(1),O,Q,qf,float(F["rope_theta"]))
  I=torch.empty((V,hkv,splits,L*hq//hkv,d),dtype=torch.float32,device=N.device)
  Z=torch.empty(I.shape[:4],dtype=torch.float32,device=N.device)
  Y=torch.empty(I.shape[:4],dtype=torch.float32,device=N.device)
  attend(qf,O,Q,data["page_table"],data["cache_seqlens"],data["k_scale"],I,Z,Y,F["sm_scale"]*F["qk_scale_factor"]*_qU)
  ag=torch.empty((V,L,hq*d),dtype=torch.bfloat16,device=N.device)
  combine(I,Z,Y,N,data["v_scale"],ag)
  return ag
 return plan
def _Cy(L,window,cfg,width):
 assert L==8,"attn_verify serves verify blocks only"
 hq,hkv,_=_ab
 def chain(batch):
  splits,chunk,_=_tm(dict(cfg,batch=batch),width)
  return _Ab(L,window,splits,chunk,_BG(window,1,hq,hkv,splits,chunk),lambda span:splits*chunk>=span)
 F=cfg["batch"]
 I=_fK(F,False,L)
 sizes=sorted({I,F}|{1<<k for k in range(I.bit_length(),F.bit_length())})
 sized=[(b,chain(b))for b in sizes]
 def plan(data):
  F=data["config"]["batch"]
  return[p for b,p in sized if b<=F or b==sizes[0]][-1](data)
 return plan
_rl=(8,0,32,86008)
def _Cx():
 I,F,N,O=_rl
 Y,V,d=_ab
 Q=dict(batch=N,q_len=I,num_q_heads=Y,num_kv_heads=V,head_dim=d,page_size=1,window=F)
 return _Cy(I,F,Q,O)
from dataclasses import dataclass
@dataclass(frozen=True)
class _D6:
 q_len:int
 sliding:bool
 heads:tuple
 page:int
 batch:str
 capacity:str
_ow=(1,8,16,24,33,48,64)
def _DT(sliding,q_len):
 return _ow if sliding else(_cO if q_len==1 else _iJ)
def _xr(batch,sliding,q_len):
 I=1
 for F in _DT(sliding,q_len):
  if batch<=F:
   return str(F)if I==F else f"{I}-{F}"
  I=F+1
 return f"{I}+"
def _uO(keys):
 if keys<=32768:
  return"<=32K"
 if keys<=163840:
  return"32K-160K"
 return">160K"
def _o_(cfg,width):
 F=cfg["window"]>0
 I="-"if F or cfg["q_len"]==1 else _uO(width*cfg["page_size"])
 return _D6(cfg["q_len"],F,(cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"]),cfg["page_size"],_xr(cfg["batch"],F,cfg["q_len"]),I)
def _D7(data):
 return _o_(data["config"],data["page_table"].shape[1])
_vE=math.log2(math.e)
def _vF(L,window,splits,chunk,attend,covers,heads=_ab,page=1,miss=None):
 hq,hkv,d=heads
 prep=_Ef(hq,hkv,1 if window else 0)
 combine=_D5(splits,L,hq,hkv)
 def plan(data):
  F=data["config"]
  ah=window+L-1 if window else data["page_table"].shape[1]*F["page_size"]
  if((F["num_q_heads"],F["num_kv_heads"],F["head_dim"])!=heads or F["page_size"]!=page or F["window"]!=window or bool(F["rope_theta"])!=bool(window)or not covers(ah)):
   return(miss or _bk)(data)
  V=F["batch"]
  ae=V*L
  N=data["qkv"].contiguous().view(ae,-1)
  O=data["k_cache"].view(torch.uint8).view(-1,hkv*d)
  Q=data["v_cache"].view(torch.uint8).view(-1,hkv*d)
  qf=torch.empty((ae,hq,d),dtype=torch.float16,device=N.device)
  prep(N,data["positions"],data["cache_loc"],data["k_scale"].view(1),data["v_scale"].view(1),O,Q,qf,float(F["rope_theta"]))
  I=torch.empty((V,hkv,splits,L*hq//hkv,d),dtype=torch.float32,device=N.device)
  Z=torch.empty(I.shape[:4],dtype=torch.float32,device=N.device)
  Y=torch.empty(I.shape[:4],dtype=torch.float32,device=N.device)
  attend(qf,O,Q,data["page_table"],data["cache_seqlens"],data["k_scale"],I,Z,Y,F["sm_scale"]*F["qk_scale_factor"]*_vE)
  ag=torch.empty((V,L,hq*d),dtype=torch.bfloat16,device=N.device)
  combine(I,Z,Y,N,data["v_scale"],ag)
  return ag
 return plan
def _Eq(L,window,cfg,width):
 assert L==8 and window,("verify_onestep serves sliding verify blocks",L,window)
 return _BL(window,cfg)
_xq={"d1s":(1,2048,1,80001,"cell"),"d1f":(1,0,1,80001,"cell"),"d16s":(1,2048,16,86001,"cell"),"d16f":(1,0,16,86001,"cell"),"d2f":(1,0,2,86001,"ad"),"d4f":(1,0,4,86001,"ad"),"d8f":(1,0,8,86001,"ad"),"d12f":(1,0,12,86001,"ad"),"d24f":(1,0,24,86001,"ad"),"d48f":(1,0,48,86001,"ad"),"d64f":(1,0,64,86001,"ad"),"d96f":(1,0,96,86001,"ad"),"d128f":(1,0,128,86001,"ad"),"d32s":(1,2048,32,86001,"cell"),"d32f":(1,0,32,86001,"cell"),"v1s":(8,2048,1,80008,"cell"),"v1f":(8,0,1,80008,"cell"),"v16s":(8,2048,16,86008,"cell"),"v16f":(8,0,16,86008,"cell"),"v32s":(8,2048,32,86008,"cell"),"v32f":(8,0,32,86008,"cell"),"v8f":(8,0,8,86008,"av"),"d8s":(1,2048,8,86001,"ob"),"d24s":(1,2048,24,86001,"ob"),"d48s":(1,2048,48,86001,"ad"),"d64s":(1,2048,64,86001,"ad"),"v8s":(8,2048,8,86008,"vo"),"v24s":(8,2048,24,86008,"vo"),"v48s":(8,2048,48,86008,"vo"),"v64s":(8,2048,64,86008,"vo"),}
_m2=0.075
_vQ={"tp8":(16,2,64),"dp":(128,16,64)}
_vR=((1,10,"tp8","sliding",1,"fixed",64),(3,2047,"tp8","sliding",1,"fixed",64),(4,3000,"tp8","full",1,"fixed",64),(8,8192,"dp","full",1,"mixed",64),(4,6000,"tp8","full",8,"fixed",64),(1,1048576,"tp8","full",8,"fixed",64),(2,9000,"tp8","full",1,"fixed",64),(4,80000,"tp8","full",1,"mixed",64),(2,20000,"dp","full",8,"fixed",64),(1,3000,"tp8","full",1,"fixed",64),(8,2047,"tp8","sliding",1,"fixed",64),(3,6000,"tp8","full",8,"fixed",64),(2,300000,"tp8","sliding",8,"fixed",64),(4,6000,"tp8","sliding",8,"fixed",64),)
def _vS(ctx,spread,q_len,page):
 F=ctx if spread=="fixed"else(math.ceil(ctx*(1+_m2))if spread=="agentic"else 4*ctx)
 return(F+q_len+page-1)//page
def _zC(cfg,width):
 return(cfg["q_len"],cfg["window"],(cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"]),cfg["page_size"],cfg["batch"],width)
def _m3(data):
 raise NotImplementedError(f"attention: no CuTe plan for {data['config']} at page-table width "f"{data['page_table'].shape[1]}")
def _xD(q_len,window,heads,page,batch,width):
 O,F,d=heads
 if q_len not in(1,8)or d!=64:
  return _m3
 N=dict(batch=batch,q_len=q_len,num_q_heads=O,num_kv_heads=F,head_dim=d,page_size=page,window=window)
 if q_len==8:
  splits,chunk,_=_wt(N,width)
  return _vF(q_len,window,splits,chunk,_D4(window,page,O,F,splits,chunk),lambda span:splits*chunk>=span,heads,page,_m3)
 splits,chunk,_=_ws(N,width)
 if not window and not _cR(q_len,window,page):
  I=((_hN//_g8[q_len]-_aY-_lc(q_len,window,0))//4//BK*BK)
  if chunk>I:
   chunk=I
   splits=-(-(width*page)//chunk)
 return _vF(q_len,window,splits,chunk,_D3(q_len,window,page,O,F,splits,chunk),lambda span:_CN(q_len,window,splits,chunk,span,page),heads,page,_m3)
def _DD():
 F={}
 for V,ag,Y,Z,I,Q,O in _vR:
  hq,ah,d=_vQ[Y]
  ae=dict(batch=V,q_len=I,num_q_heads=hq,num_kv_heads=ah,head_dim=d,page_size=O,window=2048 if Z=="sliding"else 0)
  N=_zC(ae,_vS(ag,Q,I,O))
  F[N]=F.get(N)or _xD(*N)
 return F
def _bk(data):
 I=_zC(data["config"],data["page_table"].shape[1])
 F=_fb_PLANS.get(I)
 if F is None:
  F=_fb_PLANS[I]=_xD(*I)
 return F(data)
def _DS():
 global _ce_CELLS,_d16f_PLAN,_d16s_PLAN,_d1f_PLAN,_d1f_ol_TABLE,_d1s_PLAN,_d1s_ol_TABLE,_d32f_PLAN,_d32s_PLAN,_fb_PLANS,_v16f_PLAN,_v16s_PLAN,_v1f_PLAN,_v1f_ow_TABLE,_v1s_PLAN,_v1s_ow_TABLE,_v32f_PLAN,_v32s_PLAN
 _d1s_ol_TABLE=_Ax()
 _d1s_PLAN=_C0()
 _d1f_ol_TABLE=_Av()
 _d1f_PLAN=_CY()
 _d16s_PLAN=_B9()
 _d32s_PLAN=_Cg()
 _v1s_ow_TABLE={F:_Cw(F[0],F[1],1,_k,2,I,N,O,HPC=Q)for F,(I,N,Q,O)in _rO.items()}
 _v1s_PLAN=_Dh()
 _v1f_ow_TABLE={F:_Cv(F[0],F[1],1,_k,2,I,N,O,HPC=Q)for F,(I,N,Q,O)in _rM.items()}
 _v1f_PLAN=_Df()
 _v16s_PLAN=_Ct()
 _v32s_PLAN=_Cz()
 _d16f_PLAN=_B7()
 _d32f_PLAN=_Ce()
 _v16f_PLAN=_Cr()
 _v32f_PLAN=_Cx()
 _ce_CELLS={"d1s":(_r8,_d1s_PLAN),"d1f":(_r6,_d1f_PLAN),"d16s":(_q_,_d16s_PLAN),"d32s":(_rb,_d32s_PLAN),"v1s":(_sy,_v1s_PLAN),"v1f":(_su,_v1f_PLAN),"v16s":(_rk,_v16s_PLAN),"v32s":(_rm,_v32s_PLAN),"d16f":(_q9,_d16f_PLAN),"d32f":(_ra,_d32f_PLAN),"v16f":(_rj,_v16f_PLAN),"v32f":(_rl,_v32f_PLAN)}
 _fb_PLANS=_DD()
_eo,_fD=cutlass.Uint32,cutlass.Float32
@qkv_gate_m128_dsl_user_op
def _ui(sa,sb,r,w,*,loc=None,ip=None):
 F=_X(_p(3),'{ .reg .b32 l, h, ra, rb; ''mul.rn.f32 ra, $3, $5; shl.b32 l, $6, 16; mul.rn.f32 ra, ra, l; ''mul.rn.f32 rb, $4, $5; and.b32 h, $6, 0xFFFF0000; mul.rn.f32 rb, rb, h; ''cvt.rn.bf16x2.f32 $0, rb, ra; shl.b32 l, $0, 16; and.b32 h, $0, 0xFFFF0000; ''sub.rn.f32 ra, ra, l; sub.rn.f32 rb, rb, h; ''cvt.rn.bf16x2.f32 $1, rb, ra; shl.b32 l, $1, 16; and.b32 h, $1, 0xFFFF0000; ''sub.rn.f32 ra, ra, l; sub.rn.f32 rb, rb, h; cvt.rn.bf16x2.f32 $2, rb, ra; }','=r,=r,=r,r,r,f,r',_eo(sa),_eo(sb),_fD(r),_eo(w),loc=loc,ip=ip)
 return _q(F,3,_eo,loc,ip)
@qkv_gate_m128_dsl_user_op
def _v1(s,r,w,*,loc=None,ip=None):
 return _fD(_X(_fD.mlir_type,'{ .reg .b32 t; mul.rn.f32 t, $1, $2; mul.rn.f32 $0, t, $3; }','=f,f,f,r',_fD(s),_fD(r),_eo(w),loc=loc,ip=ip))
class _Bs:
 def __init__(self,m,fmt=3,terms=3,lox2=True,na=1,fuse=1):
  assert m in(1,8)and fmt in(3,4)and terms in(1,2,3)and na in(1,2,4)
  assert m==8 or(terms,lox2)==(3,True)
  self.m,self.fmt,self.terms,self.lox2,self.na,self.fuse=m,fmt,terms,lox2,na,fuse
  self.mode,self.mt,self.split,self.rr=0,1,8,1
  self.nwk=self.nw=16
  self.ctas=16*self.split
  self.nt=32*(self.nw+1)
  self.nld=8 if fmt==4 else 6
  self.shift=self.split.bit_length()-1
  self.part=self.nw*8*20*4
  self.smem=self.part+16
  self.wbytes=self.ctas*self.nw*self.nld*512
class _Br:
 def __init__(self,rows):
  assert rows in(1,2)
  self.rows=rows
 @cute.jit
 def __call__(self,w:cute.Tensor,x:cute.Tensor,rs:cute.Tensor,wn:cute.Tensor,y:cute.Tensor,stream:cuda.CUstream):
  self.kernel(w,x,rs,wn,y).launch(use_pdl=True,grid=(256//self.rows,1,1),block=(256,1,1),min_blocks_per_mp=1,max_number_threads=(256,1,1),stream=stream)
 @cute.kernel
 def kernel(self,w:cute.Tensor,x:cute.Tensor,rs:cute.Tensor,wn:cute.Tensor,y:cute.Tensor):
  _H()
  F,_,_=cute.arch.thread_idx()
  Q,_,_=cute.arch.block_idx()
  N=2048
  wv=[[_dM(w.iterator+(Q*self.rows+r)*8192+j*N+F*8+4*h,cutlass.Float32)for j in range(4)for h in range(2)]for r in range(self.rows)]
  nv=[_lp(wn.iterator+j*N+F*8,4)for j in range(4)]
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  sv=[_dM(x.iterator+j*N+F*8+4*h,cutlass.Float32)for j in range(4)for h in range(2)]
  rr=rs[0]
  I=[_fD(0.0)]*self.rows
  for j in cutlass.range_constexpr(4):
   for e in cutlass.range_constexpr(8):
    nw=nv[j][e//2]
    xe=_v1(sv[2*j+e//4][e%4],rr,nw<<16 if e%2==0 else nw&0xFFFF0000)
    for r in cutlass.range_constexpr(self.rows):
     I[r]=_kK(wv[r][2*j+e//4][e%4],xe,I[r])
  for o in cutlass.range_constexpr(5):
   I=[a+cute.arch.shuffle_sync_bfly(a,offset=16>>o)for a in I]
  Y=utils.SmemAllocator().allocate_tensor(cutlass.Float32,cute.make_layout(8*self.rows))
  if F%32==0:
   for r in cutlass.range_constexpr(self.rows):
    Y[(F//32)*self.rows+r]=I[r]
  cute.arch.sync_threads()
  if F<self.rows:
   v=_fD(0.0)
   for q in cutlass.range_constexpr(8):
    v=v+Y[q*self.rows+F]
   y[0,Q*self.rows+F]=v
def _qF(op):
 return cute.compile(op,_R(cutlass.Float32,(256,8192)),_R(cutlass.Float32,(1,8192)),_R(cutlass.Float32,(1,)),_R(cutlass.BFloat16,(8192,)),_R(cutlass.Float32,(1,256)),cuda.CUstream(0))
def _sk(weight,op):
 F=_jm(weight,op)
 if F is None:
  return None
 I,O,N=F
 y=torch.empty((op.m,256),dtype=torch.float32,device=weight.device)
 def runner(s,rstd,w):
  raise RuntimeError("g8 RP: the T = 8 router runs inside pooler_m008's launch")
 runner.held=(I,O,y)
 runner.op,runner.e0=op,N
 return runner
def _Bt(weight,op):
 w=weight.contiguous()
 y=torch.empty((1,256),dtype=torch.float32,device=w.device)
 fn=_qF(op)
 cw,cy=from_dlpack(w,assumed_align=16),from_dlpack(y,assumed_align=16)
 def runner(s,rstd,w):
  fn(cw,from_dlpack(s,assumed_align=16),from_dlpack(rstd,assumed_align=4),from_dlpack(w,assumed_align=16),cy,_cM())
  return y
 runner.held=(w,y)
 return runner
def _ri(weight):
 if weight.dtype!=torch.float32 or tuple(weight.shape)!=(256,8192)or not weight.is_cuda:
  raise ValueError("router: CUDA FP32 [256, 8192] weights")
def _AL(weight):
 _ri(weight)
 return _sk(weight,_Bs(8))or _sk(weight,_Bs(8,fmt=4))
def _AK(weight):
 _ri(weight)
 return _Bt(weight,_Br(2))
_oi={1:_AK,8:_AL}
def _Cq():
 _qF(_Br(2))
from cutlass.cute.nvgpu import CacheEvictionPriority,CopyG2ROp,CopyR2GOp,StoreCacheMode
from cutlass.cutlass_dsl import T as _gl_T,dsl_user_op
_aF=8192
_qy=2*132
_qz=3*132
@dsl_user_op
def _cJ(a,b,c,*,loc=None,ip=None):
 return Float32(_r(Float32.mlir_type,[Float32(a).ir_value(loc=loc,ip=ip),Float32(b).ir_value(loc=loc,ip=ip),Float32(c).ir_value(loc=loc,ip=ip)],"fma.rn.f32 $0, $1, $2, $3;","=f,f,f,f"))
@dsl_user_op
def _eQ(a,b,*,loc=None,ip=None):
 return Float32(_r(Float32.mlir_type,[Float32(a).ir_value(loc=loc,ip=ip),Float32(b).ir_value(loc=loc,ip=ip)],"mul.rn.f32 $0, $1, $2;","=f,f,f"))
def _d6(s,alpha,beta,v,rstd):
 F=(v.to(Float32)*rstd).to(BFloat16).to(Float32)
 return _cJ(s,alpha,_eQ(beta,F))
class _Er:
 def __init__(self,stage:int,threads:int,ctas_per_sm:int,evict_first:bool,hold:bool,bcols:int,bt:bool,pdl:bool=False,early:bool=False):
  self.early=early
  self.input_scale=stage==2
  self.threads=threads
  self.packs=_aF//(8*threads)
  self.ctas_per_sm=ctas_per_sm
  self.evict_first=evict_first
  self.hold=hold
  self.bcols=bcols
  self.bt=bt
  self.pdl=pdl
  assert bcols==_aF or not bt
  assert bcols==_aF or bcols%(8*threads)==0 or bcols<8*threads
 @cute.jit
 def __call__(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mRs:Optional[cute.Tensor],mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32,stream):
  self.kernel(mB,mS,mO,mNS,mRs,mPostW,mPreW,mA,mBe,post_eps,pre_eps).launch(grid=[mS.shape[0],1,1],block=[self.threads,1,1],stream=stream,min_blocks_per_mp=self.ctas_per_sm,use_pdl=self.pdl)
 @cute.kernel
 def kernel(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mRs:Optional[cute.Tensor],mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32):
  N,Y=self.threads,self.packs
  F,_,_=cute.arch.thread_idx()
  Q,_,_=cute.arch.block_idx()
  O=cute.arch.lane_idx()
  ap=cute.arch.warp_idx()
  aQ=cutlass.utils.SmemAllocator()
  aL=aQ.allocate_tensor(Float32,cute.make_layout((N//32,2)),byte_alignment=16)
  gS,gO,aI=mS[Q,None],mO[Q,None],mNS[Q,None]
  aE=CacheEvictionPriority.EVICT_FIRST if const_expr(self.evict_first)else CacheEvictionPriority.EVICT_NORMAL
  am=cute.make_copy_atom(CopyG2ROp(),BFloat16,num_bits_per_copy=128,l1c_evict_priority=aE)
  an=cute.make_copy_atom(CopyG2ROp(),Float32,num_bits_per_copy=128,l1c_evict_priority=aE)
  Z=cute.make_copy_atom(CopyG2ROp(),BFloat16,num_bits_per_copy=128)
  ae=cute.make_copy_atom(CopyG2ROp(),Float32,num_bits_per_copy=128)
  aR=cute.make_copy_atom(CopyR2GOp(),BFloat16,num_bits_per_copy=128)
  aG=cute.make_copy_atom(CopyR2GOp(),Float32,num_bits_per_copy=128,store_cache_mode=StoreCacheMode.STREAMING)
  rV=cute.make_rmem_tensor((8,Y),BFloat16)
  rS=cute.make_rmem_tensor((4,2,Y),Float32)
  if const_expr(self.pdl):
   _H()
   if const_expr(not self.early):
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
  if const_expr(self.hold):
   hA=cute.make_rmem_tensor((4,2,Y),Float32)
   aD=cute.make_rmem_tensor((4,2,Y),Float32)
   aq=cute.make_rmem_tensor((8,Y),BFloat16)
   al=cute.make_rmem_tensor((8,Y),BFloat16)
  if const_expr(self.early):
   for p in cutlass.range_constexpr(Y):
    if const_expr(self.hold):
     for h in cutlass.range_constexpr(2):
      cute.copy(an,cute.local_tile(gS,(4,),(2*(p*N+F)+h,)),rS[None,h,p])
     cute.copy(Z,cute.local_tile(mPreW,(8,),(p*N+F,)),aq[None,p])
     for h in cutlass.range_constexpr(2):
      cute.copy(ae,cute.local_tile(mA,(4,),(2*(p*N+F)+h,)),hA[None,h,p])
      cute.copy(ae,cute.local_tile(mBe,(4,),(2*(p*N+F)+h,)),aD[None,h,p])
     if const_expr(self.input_scale):
      cute.copy(Z,cute.local_tile(mPostW,(8,),(p*N+F,)),al[None,p])
    else:
     for h in cutlass.range_constexpr(2):
      cute.copy(an,cute.local_tile(gS,(4,),(2*(p*N+F)+h,)),rS[None,h,p])
   if const_expr(self.pdl):
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
   for p in cutlass.range_constexpr(Y):
    if const_expr(self.bt):
     for j in cutlass.range_constexpr(8):
      rV[j,p]=mB[8*(p*N+F)+j,Q]
    elif const_expr(self.bcols==_aF):
     cute.copy(am,cute.local_tile(mB[Q,None],(8,),(p*N+F,)),rV[None,p])
    else:
     for j in cutlass.range_constexpr(8):
      rV[j,p]=BFloat16(0.0)
     if const_expr(p*N*8<self.bcols):
      if p*N+F<self.bcols//8:
       cute.copy(am,cute.local_tile(mB[Q,None],(8,),(p*N+F,)),rV[None,p])
  else:
   for p in cutlass.range_constexpr(Y):
    if const_expr(self.bt):
     for j in cutlass.range_constexpr(8):
      rV[j,p]=mB[8*(p*N+F)+j,Q]
    elif const_expr(self.bcols==_aF):
     cute.copy(am,cute.local_tile(mB[Q,None],(8,),(p*N+F,)),rV[None,p])
    else:
     for j in cutlass.range_constexpr(8):
      rV[j,p]=BFloat16(0.0)
     if const_expr(p*N*8<self.bcols):
      if p*N+F<self.bcols//8:
       cute.copy(am,cute.local_tile(mB[Q,None],(8,),(p*N+F,)),rV[None,p])
    if const_expr(self.hold):
     for h in cutlass.range_constexpr(2):
      cute.copy(an,cute.local_tile(gS,(4,),(2*(p*N+F)+h,)),rS[None,h,p])
     cute.copy(Z,cute.local_tile(mPreW,(8,),(p*N+F,)),aq[None,p])
     for h in cutlass.range_constexpr(2):
      cute.copy(ae,cute.local_tile(mA,(4,),(2*(p*N+F)+h,)),hA[None,h,p])
      cute.copy(ae,cute.local_tile(mBe,(4,),(2*(p*N+F)+h,)),aD[None,h,p])
     if const_expr(self.input_scale):
      cute.copy(Z,cute.local_tile(mPostW,(8,),(p*N+F,)),al[None,p])
   if const_expr(not self.hold):
    for p in cutlass.range_constexpr(Y):
     for h in cutlass.range_constexpr(2):
      cute.copy(an,cute.local_tile(gS,(4,),(2*(p*N+F)+h,)),rS[None,h,p])
  ah=Float32(0.0)
  for p in cutlass.range_constexpr(Y):
   if const_expr(self.input_scale):
    if const_expr(self.hold):
     rW=al[None,p]
    else:
     rW=cute.make_rmem_tensor((8,),BFloat16)
     cute.copy(Z,cute.local_tile(mPostW,(8,),(p*N+F,)),rW)
   for j in cutlass.range_constexpr(8):
    v=rV[j,p].to(Float32)
    if const_expr(self.input_scale):
     vb=_eQ(v,rW[j].to(Float32)).to(BFloat16)
     rV[j,p]=vb
     v=vb.to(Float32)
    ah=_cJ(v,v,ah)
  aP=cute.math.rsqrt(self._block_sum(aL,ah,0,O,ap)*Float32(1.0/_aF)+post_eps,fastmath=True)
  hi=O>=16
  aw=(O%2)==1
  ay=O//2
  az=16+O//2
  ah=Float32(0.0)
  for p in cutlass.range_constexpr(Y):
   if const_expr(self.hold):
    rA,aF=hA[None,None,p],aD[None,None,p]
   else:
    rA=cute.make_rmem_tensor((4,2),Float32)
    aF=cute.make_rmem_tensor((4,2),Float32)
    for h in cutlass.range_constexpr(2):
     cute.copy(ae,cute.local_tile(mA,(4,),(2*(p*N+F)+h,)),rA[None,h])
     cute.copy(ae,cute.local_tile(mBe,(4,),(2*(p*N+F)+h,)),aF[None,h])
   for j in cutlass.range_constexpr(8):
    ns=_d6(rS[j%4,j//4,p],rA[j%4,j//4],aF[j%4,j//4],rV[j,p],aP)
    rS[j%4,j//4,p]=ns
    ah=_cJ(ns,ns,ah)
   aJ=cute.make_rmem_tensor((4,),Float32)
   aK=cute.make_rmem_tensor((4,),Float32)
   for q in cutlass.range_constexpr(4):
    aB=cute.arch.shuffle_sync(rS[q,1,p]if hi else rS[q,0,p],az if aw else ay)
    aC=cute.arch.shuffle_sync(rS[q,0,p]if hi else rS[q,1,p],ay if aw else az)
    aJ[q]=aC if aw else aB
    aK[q]=aB if aw else aC
   aA=p*(2*N)+ap*64
   cute.copy(aG,aJ,cute.local_tile(aI,(4,),(aA+O,)))
   cute.copy(aG,aK,cute.local_tile(aI,(4,),(aA+32+O,)))
  ax=cute.math.rsqrt(self._block_sum(aL,ah,1,O,ap)*Float32(1.0/_aF)+pre_eps,fastmath=True)
  for p in cutlass.range_constexpr(Y):
   if const_expr(self.hold):
    rW=aq[None,p]
   else:
    rW=cute.make_rmem_tensor((8,),BFloat16)
    cute.copy(Z,cute.local_tile(mPreW,(8,),(p*N+F,)),rW)
   rO=cute.make_rmem_tensor((8,),BFloat16)
   for j in cutlass.range_constexpr(8):
    rO[j]=(rS[j%4,j//4,p]*ax*rW[j].to(Float32)).to(BFloat16)
   cute.copy(aR,rO,cute.local_tile(gO,(8,),(p*N+F,)))
  if const_expr(mRs is not None):
   if ap==0:
    mRs[Q]=ax
 @cute.jit
 def _block_sum(self,red:cute.Tensor,acc:Float32,k:cutlass.Constexpr,lane:Int32,warp:Int32):
  acc=cute.arch.warp_reduction_sum(acc)
  if lane==0:
   red[warp,k]=acc
  cute.arch.barrier()
  F=Float32(0.0)
  if lane<self.threads//32:
   F=red[lane,k]
  return cute.arch.warp_reduction_sum(F)
def _rF(rows:int):
 if rows<_eL:
  return 256,0,False,True
 return 512,3 if _qy<rows<=_qz else 2,rows<=_a2,False
_jN={}
def _C9(stage:int,rows:int,bcols:int=_aF,bt:bool=False,router:bool=False,early:bool=False):
 F=_rF(rows)
 N=(stage,*F,bcols,rows if bt else 0,router,early)
 if N not in _jN:
  n=cute.sym_int()
  def fake(dt,shape,stride):
   return cute.runtime.make_fake_tensor(dt,shape,stride=stride,assumed_align=16)
  def full(dt):
   return fake(dt,(n,_aF),(_aF,1))
  def vec(dt):
   return fake(dt,(_aF,),(1,))
  I=(fake(BFloat16,(_aF,rows),(rows,1))if bt else fake(BFloat16,(n,bcols),(bcols,1)))
  _jN[N]=cute.compile(_Er(stage,*F,bcols,bt,True,early),I,full(Float32),full(BFloat16),full(Float32),fake(Float32,(n,),(1,))if router else None,vec(BFloat16),vec(BFloat16),vec(Float32),vec(Float32),Float32(_ai),Float32(_at),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options=_b6)
 return _jN[N]
_xH=0.1767766952966369
_rE=1e-15
_vU=1.4426950408889634
_s_=-2147483648
@dsl_user_op
def _D_(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(_gl_T.f32(),[Float32(x).ir_value()],"ex2.approx.ftz.f32 $0, $1;","=f,f"))
@dsl_user_op
def _Eb(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(_gl_T.f32(),[Float32(x).ir_value()],"rcp.approx.ftz.f32 $0, $1;","=f,f"))
@dsl_user_op
def _sc(a:Float32,b:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_r(_gl_T.f32(),[Float32(a).ir_value(),Float32(b).ir_value()],"div.full.f32 $0, $1, $2;","=f,f,f"))
@dsl_user_op
def _Ea(ptr:cute.Pointer,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_gl_T.f32()]*4),[ptr.toint(loc=loc,ip=ip).ir_value()],"ld.global.nc.L1::no_allocate.v4.f32 {$0, $1, $2, $3}, [$4];","=f,=f,=f,=f,l")
 return[Float32(llvm.extractvalue(_gl_T.f32(),F,[i],loc=loc,ip=ip))for i in range(4)]
@dsl_user_op
def _Bl(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_r(_gl_T.i32(),[Int64(addr).ir_value()],"ld.global.cg.b32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _sd(a:Int32,b:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_gl_T.i32(),[Int32(a).ir_value(),Int32(b).ir_value()],"max.u32 $0, $1, $2;","=r,r,r"))
@dsl_user_op
def _DX(a:Int32,b:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_gl_T.i32(),[Int32(a).ir_value(),Int32(b).ir_value()],"min.u32 $0, $1, $2;","=r,r,r"))
@dsl_user_op
def _m6(x:Int32,kind:str,*,loc=None,ip=None)->Int32:
 return Int32(_r(_gl_T.i32(),[Int32(x).ir_value()],f"redux.sync.{kind} $0, $1, 0xffffffff;","=r,r",side_effects=True))
@dsl_user_op
def _zI(b:Float32,*,loc=None,ip=None)->Int32:
 F=Int32(llvm.bitcast(_gl_T.i32(),Float32(b).ir_value(loc=loc,ip=ip),loc=loc,ip=ip))
 return F^((F>>31)&Int32(0x7FFFFFFF))
def _hG(c,a,b):
 return Int32(cutlass.select_(c,Int32(a),Int32(b)))
def _tL(v,i,j):
 F=_sd(v[i],v[j])
 v[j]=_DX(v[i],v[j])
 v[i]=F
def _lG(j,lane):
 return(j//4)*128+4*lane+(j%4)
@cute.jit
def _Bm(raw:cute.Tensor,mLogits:cute.Tensor,t:Int32,lane:Int32,cg:cutlass.Constexpr=False,nks:cutlass.Constexpr=1):
 F=mLogits.iterator+Int64(t)*_w
 for h in cutlass.range_constexpr(2):
  if const_expr(cg):
   v=_eg((F+(h*128+4*lane)).toint())
  else:
   if cutlass.const_expr(nks==1):
    v=_Ea(F+(h*128+4*lane))
   else:
    v=_vT(F+(h*128+4*lane))
    for k in cutlass.range_constexpr(1,nks):
     u=_vT(F+(k*8*_w+h*128+4*lane))
     v=[v[q]+u[q]for q in range(4)]
  for q in cutlass.range_constexpr(4):
   raw[h*4+q]=v[q]
@cute.jit
def _zJ(key:cute.Tensor,lane:Int32)->Int32:
 F=Int32(0)
 O=Int32(0)
 for r in cutlass.range_constexpr(_a):
  Q=Int32(_s_)
  N=Int32(-1)
  for j in cutlass.range_constexpr(8):
   I=(((F>>j)&1)==0)&((N<0)|(key[j]>Q))
   Q=_hG(I,key[j],Q)
   N=_hG(I,j,N)
  Y=_m6(Q,"max.s32")
  Z=4*lane+N+_hG(N>=4,124,0)
  V=_m6(_hG((N>=0)&(Q==Y),Z,_w),"min.s32")
  ae=(N>=0)&(Z==V)
  F=_hG(ae,F|(Int32(1)<<N),F)
  O=_hG(lane==r,V,O)
 return O
def _H(full=False):
 _r(None,[],"fence.acq_rel.gpu;"if full else"fence.acquire.gpu;","",side_effects=True)
_ta=_w//32
@cute.jit
def _l3(mLogits:cute.Tensor,mBias:cute.Tensor,mIds:cute.Tensor,mW:cute.Tensor,mLocal:cute.Tensor,mLs:cute.Tensor,t:Int32,lane:Int32,s_pick:cute.Tensor,s_score:cute.Tensor,cg:cutlass.Constexpr=False,nks:cutlass.Constexpr=1):
 aw=cute.make_rmem_tensor(cute.make_layout(8),Float32)
 _Bm(aw,mLogits,t,lane,cg,nks)
 N=cute.make_rmem_tensor(cute.make_layout(8),Float32)
 for j in cutlass.range_constexpr(8):
  N[j]=mBias[_lG(j,lane)]
 ae=N[0]
 for j in cutlass.range_constexpr(1,8):
  ae=cutlass.max(ae,N[j])
 ub=_m6(_zI(Float32(1.0)+ae),"max.s32")
 al=cutlass.max(ub,0x00FFFFFF)-0x00FFFFFF
 Y=cute.make_rmem_tensor(cute.make_layout(8),Int32)
 for j in cutlass.range_constexpr(8):
  Y[j]=(255-_lG(j,lane))-al*256
 ah=Float32(-_xH)
 aq=Float32(_vU)
 ls=_Bl(mLs.iterator.toint())
 d=cute.make_rmem_tensor(cute.make_layout(8),Float32)
 aj=cute.make_rmem_tensor(cute.make_layout(8),Float32)
 for j in cutlass.range_constexpr(8):
  d[j]=_D_((aw[j]*ah)*aq)+Float32(1.0)
  aj[j]=_Eb(d[j])
 am=d[0]>Float32(2.0**126)
 for j in cutlass.range_constexpr(1,8):
  am=am|(d[j]>Float32(2.0**126))
 if cute.arch.vote_any_sync(am):
  for j in cutlass.range_constexpr(8):
   aj[j]=_sc(Float32(1.0),d[j])
 F=cute.make_rmem_tensor(cute.make_layout(8),Int32)
 for j in cutlass.range_constexpr(8):
  s_score[_lG(j,lane)]=aj[j]
  ax=Int32(llvm.bitcast(_gl_T.i32(),(aj[j]+N[j]).ir_value()))
  F[j]=cutlass.max(ax,al)*256+Y[j]
 for a_,b_ in((0,1),(2,3),(0,2),(1,3),(1,2)):
  _tL(F,a_,b_)
  _tL(F,a_+4,b_+4)
 for i in cutlass.range_constexpr(4):
  F[i]=_sd(F[i],F[7-i])
 for a_,b_ in((0,2),(1,3),(0,1),(2,3)):
  _tL(F,a_,b_)
 V=F[3]
 ag=Int32(0)
 for r in cutlass.range_constexpr(_a):
  Z=_m6(F[0],"max.u32")
  ak=F[0]==Z
  if ak:
   s_pick[r]=Z
  F[0]=_hG(ak,F[1],F[0])
  F[1]=_hG(ak,F[2],F[1])
  F[2]=_hG(ak,F[3],F[2])
  ag=Z
 cute.arch.sync_warp()
 Q=255-(s_pick[lane%8]&255)
 if cute.arch.vote_any_sync(((ag>>8)==0)|(_sd(V,ag)==V)):
  au=cute.make_rmem_tensor(cute.make_layout(8),Int32)
  for j in cutlass.range_constexpr(8):
   au[j]=_zI(s_score[_lG(j,lane)]+N[j])
  Q=_zJ(au,lane)
 sc=s_score[Q]
 O=sc+cute.arch.shuffle_sync_bfly(sc,offset=1)
 O=O+cute.arch.shuffle_sync_bfly(O,offset=2)
 O=O+cute.arch.shuffle_sync_bfly(O,offset=4)
 wt=_sc(sc,O+Float32(_rE))
 if lane<_a:
  mIds[t,lane]=Q
  mW[t,lane]=wt
  mLocal[t,lane]=(Q-ls)&255
class _xI:
 wt=False
 def __init__(self,xt:bool):
  self.xt=xt
 @cute.jit
 def __call__(self,mLogits:cute.Tensor,mBias:cute.Tensor,mIds:cute.Tensor,mW:cute.Tensor,mLocal:cute.Tensor,mLs:cute.Tensor,mX:cute.Tensor,mNw:cute.Tensor,mY:cute.Tensor,eps:Float32,stream):
  self.kernel(mLogits,mBias,mIds,mW,mLocal,mLs,mX,mNw,mY,eps).launch(grid=[mY.shape[0],1,1],block=[_w+32,1,1],stream=stream,use_pdl=True)
 @cute.kernel
 def kernel(self,mLogits:cute.Tensor,mBias:cute.Tensor,mIds:cute.Tensor,mW:cute.Tensor,mLocal:cute.Tensor,mLs:cute.Tensor,mX:cute.Tensor,mNw:cute.Tensor,mY:cute.Tensor,eps:Float32):
  I,_,_=cute.arch.thread_idx()
  V,_,_=cute.arch.block_idx()
  ag=cute.arch.lane_idx()
  al=cute.arch.make_warp_uniform(cute.arch.warp_idx())
  O=cutlass.utils.SmemAllocator()
  F=O.allocate_tensor(Float32,cute.make_layout((8,)),byte_alignment=16)
  ak=O.allocate_tensor(Int32,cute.make_layout((_a,)),byte_alignment=16)
  Z=O.allocate_tensor(Float32,cute.make_layout((_w,)),byte_alignment=16)
  ah=cute.make_copy_atom(CopyG2ROp(),BFloat16,num_bits_per_copy=128)
  au=cute.make_copy_atom(CopyR2GOp(),BFloat16,num_bits_per_copy=128)
  _H(True)
  if al==_ta:
   if const_expr(self.wt):
    cute.arch.griddepcontrol_wait()
   _l3(mLogits,mBias,mIds,mW,mLocal,mLs,V,ag,ak,Z,self.wt)
  else:
   rX=cute.make_rmem_tensor((8,2),BFloat16)
   rW=cute.make_rmem_tensor((8,2),BFloat16)
   for h in cutlass.range_constexpr(2):
    cute.copy(ah,cute.local_tile(mNw,(8,),(h*_w+I,)),rW[None,h])
   cute.arch.griddepcontrol_wait()
   cute.arch.griddepcontrol_launch_dependents()
   for h in cutlass.range_constexpr(2):
    if const_expr(self.xt):
     for j in cutlass.range_constexpr(8):
      rX[j,h]=mX[8*(h*_w+I)+j,V]
    else:
     cute.copy(ah,cute.local_tile(mX[V,None],(8,),(h*_w+I,)),rX[None,h])
   Q=[rX[k%8,k//8].to(Float32)for k in range(16)]
   q=[cute.math.fma(Q[2*j],Q[2*j],Q[2*j+1]*Q[2*j+1])for j in range(8)]
   s=((q[0]+q[1])+(q[2]+q[3]))+((q[4]+q[5])+(q[6]+q[7]))
   for aj in(16,8,4,2,1):
    s=s+cute.arch.shuffle_sync_bfly(s,offset=aj)
   if ag==0:
    F[al]=s
   cute.arch.barrier(barrier_id=1,number_of_threads=_w)
   N=[F[i]for i in range(8)]
   an=((N[0]+N[4])+(N[2]+N[6]))+((N[1]+N[5])+(N[3]+N[7]))
   aq=cute.math.rsqrt(an*(1.0/_o)+eps,fastmath=True)
   rO=cute.make_rmem_tensor((8,2),BFloat16)
   for h in cutlass.range_constexpr(2):
    for j in cutlass.range_constexpr(8):
     rO[j,h]=((rX[j,h].to(Float32)*aq)*rW[j,h].to(Float32)).to(BFloat16)
    cute.copy(au,rO[None,h],cute.local_tile(mY[V,None],(8,),(h*_w+I,)))
_ik={}
def _m7(rows:int,xt:bool,cls=None):
 F=(rows if xt else 0)if cls is None else-1
 if F not in _ik:
  n=cute.sym_int()
  def fake(dt,shape,stride,align=16):
   return cute.runtime.make_fake_tensor(dt,shape,stride=stride,assumed_align=align)
  x=fake(BFloat16,(_o,rows),(rows,1))if xt else fake(BFloat16,(n,_o),(_o,1))
  _ik[F]=cute.compile((cls or _xI)(xt),fake(Float32,(n,_w),(_w,1)),fake(Float32,(_w,),(1,)),fake(Int32,(n,_a),(_a,1)),fake(Float32,(n,_a),(_a,1)),fake(Int32,(n,_a),(_a,1)),fake(Int32,(1,),(1,),4),x,fake(BFloat16,(_o,),(1,)),fake(BFloat16,(n,_o),(_o,1)),Float32(_at),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options=_b6)
 return _ik[F]
_mF=_aF//_a
_iF=_mF//8
@dsl_user_op
def _d3(addr:Int32,rank:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_r(_gl_T.i32(),[Int32(addr).ir_value(),Int32(rank).ir_value()],"mapa.shared::cluster.u32 $0, $1, $2;","=r,r,r"))
@dsl_user_op
def _jB(addr:Int32,val:Float32,bar:Int32,*,loc=None,ip=None):
 _r(None,[Int32(addr).ir_value(),Float32(val).ir_value(),Int32(bar).ir_value()],"st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [$0], $1, [$2];","r,f,r,~{memory}",side_effects=True)
@dsl_user_op
def _hO(bar:Int32,nbytes:int,*,loc=None,ip=None):
 _r(None,[Int32(bar).ir_value()],"{ mbarrier.init.shared::cta.b64 [$0], 1; "f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], {nbytes}; ""fence.mbarrier_init.release.cluster; }","r,~{memory}",side_effects=True)
@dsl_user_op
def _jy(bar:Int32,*,loc=None,ip=None):
 _r(None,[Int32(bar).ir_value()],"{ .reg .pred p; W${:uid}: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], 0; ""@!p bra W${:uid}; }","r,~{memory}",side_effects=True)
@dsl_user_op
def _l0(*,loc=None,ip=None):
 _r(None,[],"barrier.cluster.arrive.release.aligned;","~{memory}",side_effects=True)
@dsl_user_op
def _n6(*,loc=None,ip=None):
 _r(None,[],"barrier.cluster.wait.acquire.aligned;","~{memory}",side_effects=True)
class _Em:
 def __init__(self,stage:int,bcols:int,floor:bool=False):
  self.input_scale=stage==2
  self.sliced=bcols<_aF
  self.floor=floor
  assert bcols in(_mF,_aF)
 @cute.jit
 def __call__(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mRs:Optional[cute.Tensor],mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32,stream):
  self.kernel(mB,mS,mO,mNS,mRs,mPostW,mPreW,mA,mBe,post_eps,pre_eps).launch(grid=[_a,mS.shape[0],1],block=[_c,1,1],cluster=[_a,1,1],stream=stream,use_pdl=True)
 @cute.kernel
 def kernel(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mRs:Optional[cute.Tensor],mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32):
  F,_,_=cute.arch.thread_idx()
  k,ag,_=cute.arch.block_idx()
  ah=cute.arch.lane_idx()
  al=cute.arch.make_warp_uniform(cute.arch.warp_idx())
  ak=cutlass.utils.SmemAllocator()
  ax=ak.allocate_tensor(Float32,cute.make_layout((_c//32,2)),byte_alignment=16)
  N=ak.allocate_tensor(Float32,cute.make_layout((_a,)),byte_alignment=16)
  aL=ak.allocate_tensor(Int64,cute.make_layout((1,)),byte_alignment=8)
  Y=Int32(N.iterator.toint())
  Q=Int32(aL.iterator.toint())
  V=cute.make_copy_atom(CopyG2ROp(),BFloat16,num_bits_per_copy=128)
  aj=cute.make_copy_atom(CopyG2ROp(),Float32,num_bits_per_copy=128)
  aI=cute.make_copy_atom(CopyR2GOp(),BFloat16,num_bits_per_copy=128)
  aJ=cute.make_copy_atom(CopyR2GOp(),Float32,num_bits_per_copy=128,store_cache_mode=StoreCacheMode.STREAMING)
  gB,gS,gO,aN=mB[ag,None],mS[ag,None],mO[ag,None],mNS[ag,None]
  q=k*_iF+F
  _H()
  if F==0:
   _hO(Q,4*_a)
  _l0()
  rS=cute.make_rmem_tensor((4,2),Float32)
  rA=cute.make_rmem_tensor((4,2),Float32)
  aq=cute.make_rmem_tensor((4,2),Float32)
  au=cute.make_rmem_tensor((8,),BFloat16)
  am=cute.make_rmem_tensor((8,),BFloat16)
  for h in cutlass.range_constexpr(2):
   cute.copy(aj,cute.local_tile(gS,(4,),(2*q+h,)),rS[None,h])
   cute.copy(aj,cute.local_tile(mA,(4,),(2*q+h,)),rA[None,h])
   cute.copy(aj,cute.local_tile(mBe,(4,),(2*q+h,)),aq[None,h])
  cute.copy(V,cute.local_tile(mPreW,(8,),(q,)),au)
  if const_expr(self.input_scale):
   cute.copy(V,cute.local_tile(mPostW,(8,),(q,)),am)
  ap=const_expr(not self.sliced and not self.floor)
  if const_expr(ap and self.input_scale):
   ae=cute.make_rmem_tensor((8,_a),BFloat16)
   for m in cutlass.range_constexpr(_a):
    cute.copy(V,cute.local_tile(mPostW,(8,),(m*_iF+F,)),ae[None,m])
  rN=cute.make_rmem_tensor((4,2),Float32)
  _n6()
  if const_expr(self.sliced):
   if k!=0:
    I=Float32(0.0)
    for j in cutlass.range_constexpr(8):
     Z=_d6(rS[j%4,j//4],rA[j%4,j//4],aq[j%4,j//4],BFloat16(0.0),Float32(1.0))
     rN[j%4,j//4]=Z
     I=_cJ(Z,Z,I)
    az=self._bsum(ax,I,1,ah,al)
    if F<_a:
     _jB(_d3(Y+4*k,F),az,_d3(Q,F))
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  if const_expr(self.sliced):
   go=k==0
  else:
   go=k<_a
  if go:
   rV=cute.make_rmem_tensor((8,),BFloat16)
   I=Float32(0.0)
   if const_expr(not self.floor):
    cute.copy(V,cute.local_tile(gB,(8,),(q,)),rV)
    if const_expr(self.input_scale):
     for j in cutlass.range_constexpr(8):
      rV[j]=_eQ(rV[j].to(Float32),am[j].to(Float32)).to(BFloat16)
    if const_expr(ap):
     rF=cute.make_rmem_tensor((8,_a),BFloat16)
     for m in cutlass.range_constexpr(_a):
      cute.copy(V,cute.local_tile(gB,(8,),(m*_iF+F,)),rF[None,m])
     for m in cutlass.range_constexpr(_a):
      for j in cutlass.range_constexpr(8):
       v=rF[j,m].to(Float32)
       if const_expr(self.input_scale):
        v=_eQ(v,ae[j,m].to(Float32)).to(BFloat16).to(Float32)
       I=_cJ(v,v,I)
    else:
     for j in cutlass.range_constexpr(8):
      v=rV[j].to(Float32)
      I=_cJ(v,v,I)
   ay=Float32(1.0)
   if const_expr(not self.floor):
    ay=cute.math.rsqrt(self._bsum(ax,I,0,ah,al)*Float32(1.0/_aF)+post_eps,fastmath=True)
   I=Float32(0.0)
   for j in cutlass.range_constexpr(8):
    if const_expr(self.floor):
     Z=rS[j%4,j//4]
    else:
     Z=_d6(rS[j%4,j//4],rA[j%4,j//4],aq[j%4,j//4],rV[j],ay)
    rN[j%4,j//4]=Z
    I=_cJ(Z,Z,I)
   az=self._bsum(ax,I,1,ah,al)
   if F<_a:
    _jB(_d3(Y+4*k,F),az,_d3(Q,F))
  _jy(Q)
  aD=((N[0]+N[1])+(N[2]+N[3]))+((N[4]+N[5])+(N[6]+N[7]))
  an=cute.math.rsqrt(aD*Float32(1.0/_aF)+pre_eps,fastmath=True)
  for h in cutlass.range_constexpr(2):
   cute.copy(aJ,rN[None,h],cute.local_tile(aN,(4,),(2*q+h,)))
  rO=cute.make_rmem_tensor((8,),BFloat16)
  for j in cutlass.range_constexpr(8):
   rO[j]=(rN[j%4,j//4]*an*au[j].to(Float32)).to(BFloat16)
  cute.copy(aI,rO,cute.local_tile(gO,(8,),(q,)))
  if const_expr(mRs is not None):
   if k==0:
    if F==0:
     mRs[ag]=an
 @cute.jit
 def _bsum(self,red:cute.Tensor,acc:Float32,slot:cutlass.Constexpr,lane:Int32,warp:Int32):
  acc=cute.arch.warp_reduction_sum(acc)
  if lane==0:
   red[warp,slot]=acc
  cute.arch.barrier()
  return(red[0,slot]+red[1,slot])+(red[2,slot]+red[3,slot])
class _Ep:
 def __init__(self,threads:int):
  self.threads=threads
  self.packs=_aF//(8*threads)
 @cute.jit
 def __call__(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mRs:Optional[cute.Tensor],mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32,stream):
  self.kernel(mB,mS,mO,mNS,mRs,mPostW,mPreW,mA,mBe,post_eps,pre_eps).launch(grid=[mS.shape[0],1,1],block=[self.threads,1,1],stream=stream,use_pdl=True)
 @cute.kernel
 def kernel(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mRs:Optional[cute.Tensor],mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32):
  Q,PK=self.threads,self.packs
  F,_,_=cute.arch.thread_idx()
  I,_,_=cute.arch.block_idx()
  gO,V=mO[I,None],mNS[I,None]
  N=cute.make_copy_atom(CopyR2GOp(),BFloat16,num_bits_per_copy=128)
  O=cute.make_copy_atom(CopyR2GOp(),Float32,num_bits_per_copy=128,store_cache_mode=StoreCacheMode.STREAMING)
  _H()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  Z=cute.make_rmem_tensor((4,),Float32)
  Y=cute.make_rmem_tensor((8,),BFloat16)
  for j in cutlass.range_constexpr(4):
   Z[j]=post_eps
  for j in cutlass.range_constexpr(8):
   Y[j]=pre_eps.to(BFloat16)
  for p in cutlass.range_constexpr(PK):
   for h in cutlass.range_constexpr(2):
    cute.copy(O,Z,cute.local_tile(V,(4,),(2*(p*Q+F)+h,)))
   cute.copy(N,Y,cute.local_tile(gO,(8,),(p*Q+F,)))
  if const_expr(mRs is not None):
   if F==0:
    mRs[I]=post_eps
_mG={}
def _tF(stage:int,bcols:int,router:bool,floor:bool=False,fl_threads:int=0,bt_rows:int=0):
 F=(stage,bcols,router,floor,fl_threads,bt_rows)
 if F not in _mG:
  n=cute.sym_int()
  def fake(dt,shape,stride):
   return cute.runtime.make_fake_tensor(dt,shape,stride=stride,assumed_align=16)
  def full(dt):
   return fake(dt,(n,_aF),(_aF,1))
  def vec(dt):
   return fake(dt,(_aF,),(1,))
  _mG[F]=cute.compile(_Ep(fl_threads)if fl_threads else _Em(stage,bcols,floor),fake(BFloat16,(_aF,bt_rows),(bt_rows,1))if bt_rows else fake(BFloat16,(n,bcols),(bcols,1)),full(Float32),full(BFloat16),full(Float32),fake(Float32,(n,),(1,))if router else None,vec(BFloat16),vec(BFloat16),vec(Float32),vec(Float32),Float32(_ai),Float32(_at),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options=_b6)
 return _mG[F]
class _A5:
 ens=False
 @cute.jit
 def __call__(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mRs:Optional[cute.Tensor],mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32,stream):
  self.kernel(mB,mS,mO,mNS,mPostW,mPreW,mA,mBe,post_eps,pre_eps).launch(grid=[_a,mS.shape[0],1],block=[_c,1,1],stream=stream,use_pdl=True)
 @cute.kernel
 def kernel(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32):
  I,_,_=cute.arch.thread_idx()
  k,ag,_=cute.arch.block_idx()
  al=cute.arch.lane_idx()
  aq=cute.arch.make_warp_uniform(cute.arch.warp_idx())
  aC=cutlass.utils.SmemAllocator()
  ay=aC.allocate_tensor(Float32,cute.make_layout((_c//32,2)),byte_alignment=16)
  Z=cute.make_copy_atom(CopyG2ROp(),BFloat16,num_bits_per_copy=128)
  N=cute.make_copy_atom(CopyG2ROp(),Float32,num_bits_per_copy=128)
  aD=cute.make_copy_atom(CopyR2GOp(),BFloat16,num_bits_per_copy=128)
  ae=cute.make_copy_atom(CopyR2GOp(),Float32,num_bits_per_copy=128,store_cache_mode=StoreCacheMode.STREAMING)
  gB,gS,gO,ak=mB[ag,None],mS[ag,None],mO[ag,None],mNS[ag,None]
  q=k*_iF+I
  _H()
  Q=Float32(0.0)
  for m in cutlass.range_constexpr(1,_a):
   tS=cute.make_rmem_tensor((4,2),Float32)
   tA=cute.make_rmem_tensor((4,2),Float32)
   for h in cutlass.range_constexpr(2):
    cute.copy(N,cute.local_tile(gS,(4,),(2*(m*_iF+I)+h,)),tS[None,h])
    cute.copy(N,cute.local_tile(mA,(4,),(2*(m*_iF+I)+h,)),tA[None,h])
   for j in cutlass.range_constexpr(8):
    ns=_cJ(tS[j%4,j//4],tA[j%4,j//4],Float32(0.0))
    Q=_cJ(ns,ns,Q)
  Y=cute.make_rmem_tensor((4,2),Float32)
  ax=cute.make_rmem_tensor((4,2),Float32)
  am=cute.make_rmem_tensor((4,2),Float32)
  V=cute.make_rmem_tensor((8,),BFloat16)
  rS=cute.make_rmem_tensor((4,2),Float32)
  rA=cute.make_rmem_tensor((4,2),Float32)
  ap=cute.make_rmem_tensor((8,),BFloat16)
  for h in cutlass.range_constexpr(2):
   cute.copy(N,cute.local_tile(gS,(4,),(2*I+h,)),Y[None,h])
   cute.copy(N,cute.local_tile(mA,(4,),(2*I+h,)),ax[None,h])
   cute.copy(N,cute.local_tile(mBe,(4,),(2*I+h,)),am[None,h])
   cute.copy(N,cute.local_tile(gS,(4,),(2*q+h,)),rS[None,h])
   cute.copy(N,cute.local_tile(mA,(4,),(2*q+h,)),rA[None,h])
  cute.copy(Z,cute.local_tile(mPostW,(8,),(I,)),V)
  cute.copy(Z,cute.local_tile(mPreW,(8,),(q,)),ap)
  rN=cute.make_rmem_tensor((4,2),Float32)
  for j in cutlass.range_constexpr(8):
   rN[j%4,j//4]=_cJ(rS[j%4,j//4],rA[j%4,j//4],Float32(0.0))
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  rV=cute.make_rmem_tensor((8,),BFloat16)
  cute.copy(Z,cute.local_tile(gB,(8,),(I,)),rV)
  if const_expr(self.ens):
   if k!=0:
    for h in cutlass.range_constexpr(2):
     cute.copy(ae,rN[None,h],cute.local_tile(ak,(4,),(2*q+h,)))
  aj=Float32(0.0)
  for j in cutlass.range_constexpr(8):
   vb=_eQ(rV[j].to(Float32),V[j].to(Float32)).to(BFloat16)
   rV[j]=vb
   v=vb.to(Float32)
   aj=_cJ(v,v,aj)
  aB=cute.math.rsqrt(self._bsum(ay,aj,0,al,aq)*Float32(1.0/_aF)+post_eps,fastmath=True)
  for j in cutlass.range_constexpr(8):
   ns=_d6(Y[j%4,j//4],ax[j%4,j//4],am[j%4,j//4],rV[j],aB)
   Y[j%4,j//4]=ns
   Q=_cJ(ns,ns,Q)
  if const_expr(self.ens):
   if k==0:
    for h in cutlass.range_constexpr(2):
     cute.copy(ae,Y[None,h],cute.local_tile(ak,(4,),(2*q+h,)))
  aw=cute.math.rsqrt(self._bsum(ay,Q,1,al,aq)*Float32(1.0/_aF)+pre_eps,fastmath=True)
  if k==0:
   for j in cutlass.range_constexpr(8):
    rN[j%4,j//4]=Y[j%4,j//4]
  if const_expr(not self.ens):
   for h in cutlass.range_constexpr(2):
    cute.copy(ae,rN[None,h],cute.local_tile(ak,(4,),(2*q+h,)))
  rO=cute.make_rmem_tensor((8,),BFloat16)
  for j in cutlass.range_constexpr(8):
   rO[j]=(rN[j%4,j//4]*aw*ap[j].to(Float32)).to(BFloat16)
  cute.copy(aD,rO,cute.local_tile(gO,(8,),(q,)))
 @cute.jit
 def _bsum(self,red:cute.Tensor,acc:Float32,slot:cutlass.Constexpr,lane:Int32,warp:Int32):
  acc=cute.arch.warp_reduction_sum(acc)
  if lane==0:
   red[warp,slot]=acc
  cute.arch.barrier()
  return(red[0,slot]+red[1,slot])+(red[2,slot]+red[3,slot])
class _De(_A5):
 ens=True
_jC={}
def _lv(ens=False):
 if ens not in _jC:
  n=cute.sym_int()
  def fake(dt,shape,stride):
   return cute.runtime.make_fake_tensor(dt,shape,stride=stride,assumed_align=16)
  def full(dt):
   return fake(dt,(n,_aF),(_aF,1))
  def vec(dt):
   return fake(dt,(_aF,),(1,))
  _jC[ens]=cute.compile((_De if ens else _A5)(),fake(BFloat16,(n,_mF),(_mF,1)),full(Float32),full(BFloat16),full(Float32),None,vec(BFloat16),vec(BFloat16),vec(Float32),vec(Float32),Float32(_ai),Float32(_at),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options=_b6)
 return _jC[ens]
class _En:
 def __init__(self,stage:int,bt:bool,early:bool):
  self.input_scale=stage==2
  self.bt=bt
  self.early=early
 @cute.jit
 def __call__(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mRs:Optional[cute.Tensor],mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32,stream):
  self.kernel(mB,mS,mO,mNS,mPostW,mPreW,mA,mBe,post_eps,pre_eps).launch(grid=[_a,mS.shape[0]//_a,1],block=[_w,1,1],cluster=[_a,1,1],stream=stream,use_pdl=True)
 @cute.kernel
 def kernel(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32):
  R=_a
  Y,_,_=cute.arch.thread_idx()
  k,g,_=cute.arch.block_idx()
  al=cute.arch.lane_idx()
  au=cute.arch.make_warp_uniform(cute.arch.warp_idx())
  ah=cutlass.utils.SmemAllocator()
  az=ah.allocate_tensor(Float32,cute.make_layout((R,_w//32,2)),byte_alignment=16)
  ag=ah.allocate_tensor(Float32,cute.make_layout((R,_a,2)),byte_alignment=16)
  aD=ah.allocate_tensor(Int64,cute.make_layout((2,)),byte_alignment=8)
  Z=Int32(ag.iterator.toint())
  O=Int32(aD.iterator.toint())
  am=cute.make_copy_atom(CopyG2ROp(),BFloat16,num_bits_per_copy=64)
  aA=cute.make_copy_atom(CopyG2ROp(),BFloat16,num_bits_per_copy=128)
  V=cute.make_copy_atom(CopyG2ROp(),Float32,num_bits_per_copy=128)
  aH=cute.make_copy_atom(CopyR2GOp(),BFloat16,num_bits_per_copy=64)
  aC=cute.make_copy_atom(CopyR2GOp(),Float32,num_bits_per_copy=128,store_cache_mode=StoreCacheMode.STREAMING)
  q=k*(_mF//4)+Y
  r0=g*R
  _H(True)
  if Y==0:
   _hO(O,4*R*_a)
   _hO(O+8,4*R*_a)
  _l0()
  rA=cute.make_rmem_tensor((4,),Float32)
  ay=cute.make_rmem_tensor((4,),Float32)
  ap=cute.make_rmem_tensor((4,),BFloat16)
  aj=cute.make_rmem_tensor((4,),BFloat16)
  rS=cute.make_rmem_tensor((4,R),Float32)
  cute.copy(V,cute.local_tile(mA,(4,),(q,)),rA)
  cute.copy(V,cute.local_tile(mBe,(4,),(q,)),ay)
  cute.copy(am,cute.local_tile(mPreW,(4,),(q,)),ap)
  if const_expr(self.input_scale):
   cute.copy(am,cute.local_tile(mPostW,(4,),(q,)),aj)
  if const_expr(self.early):
   for i in cutlass.range_constexpr(R):
    cute.copy(V,cute.local_tile(mS[r0+i,None],(4,),(q,)),rS[None,i])
  _n6()
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  if const_expr(self.bt):
   rV=cute.make_rmem_tensor((R,4),BFloat16)
   for c in cutlass.range_constexpr(4):
    cute.copy(aA,cute.local_tile(mB[4*q+c,None],(R,),(g,)),rV[None,c])
  else:
   rV=cute.make_rmem_tensor((4,R),BFloat16)
   for i in cutlass.range_constexpr(R):
    cute.copy(am,cute.local_tile(mB[r0+i,None],(4,),(q,)),rV[None,i])
  if const_expr(not self.early):
   for i in cutlass.range_constexpr(R):
    cute.copy(V,cute.local_tile(mS[r0+i,None],(4,),(q,)),rS[None,i])
  rF=cute.make_rmem_tensor((4,R),Float32)
  N=cute.make_rmem_tensor((R,),Float32)
  for i in cutlass.range_constexpr(R):
   N[i]=Float32(0.0)
   for c in cutlass.range_constexpr(4):
    v=rV[i,c].to(Float32)if const_expr(self.bt)else rV[c,i].to(Float32)
    if const_expr(self.input_scale):
     v=_eQ(v,aj[c].to(Float32)).to(BFloat16).to(Float32)
    rF[c,i]=v
    N[i]=_cJ(v,v,N[i])
  I=cute.make_rmem_tensor((R,),Float32)
  self._gather(az,ag,N,I,0,Z,O,k,Y,al,au)
  for i in cutlass.range_constexpr(R):
   I[i]=cute.math.rsqrt(I[i]*Float32(1.0/_aF)+post_eps,fastmath=True)
  for i in cutlass.range_constexpr(R):
   N[i]=Float32(0.0)
   for c in cutlass.range_constexpr(4):
    ns=_d6(rS[c,i],rA[c],ay[c],rF[c,i].to(BFloat16),I[i])
    rS[c,i]=ns
    N[i]=_cJ(ns,ns,N[i])
  self._gather(az,ag,N,I,1,Z,O,k,Y,al,au)
  for i in cutlass.range_constexpr(R):
   ax=cute.math.rsqrt(I[i]*Float32(1.0/_aF)+pre_eps,fastmath=True)
   cute.copy(aC,rS[None,i],cute.local_tile(mNS[r0+i,None],(4,),(q,)))
   rO=cute.make_rmem_tensor((4,),BFloat16)
   for c in cutlass.range_constexpr(4):
    rO[c]=(rS[c,i]*ax*ap[c].to(Float32)).to(BFloat16)
   cute.copy(aH,rO,cute.local_tile(mO[r0+i,None],(4,),(q,)))
 @cute.jit
 def _gather(self,red:cute.Tensor,part:cute.Tensor,acc:cute.Tensor,tot:cute.Tensor,slot:cutlass.Constexpr,a_part:Int32,a_bar:Int32,k:Int32,tidx:Int32,lane:Int32,warp:Int32):
  R=_a
  for i in cutlass.range_constexpr(R):
   s=cute.arch.warp_reduction_sum(acc[i])
   if lane==0:
    red[i,warp,slot]=s
  cute.arch.barrier()
  if tidx<R*_a:
   i=tidx%R
   I=tidx//R
   p=(((red[i,0,slot]+red[i,1,slot])+(red[i,2,slot]+red[i,3,slot]))+((red[i,4,slot]+red[i,5,slot])+(red[i,6,slot]+red[i,7,slot])))
   _jB(_d3(a_part+4*(i+R*(k+_a*slot)),I),p,_d3(a_bar+8*slot,I))
  _jy(a_bar+8*slot)
  for i in cutlass.range_constexpr(R):
   tot[i]=((part[i,0,slot]+part[i,1,slot])+(part[i,2,slot]+part[i,3,slot]))+((part[i,4,slot]+part[i,5,slot])+(part[i,6,slot]+part[i,7,slot]))
_jz={}
def _CS(stage:int,rows:int,bt:bool,early:bool=False):
 F=(stage,rows if bt else 0,bt,early)
 if F not in _jz:
  n=cute.sym_int()
  def fake(dt,shape,stride):
   return cute.runtime.make_fake_tensor(dt,shape,stride=stride,assumed_align=16)
  def full(dt):
   return fake(dt,(n,_aF),(_aF,1))
  def vec(dt):
   return fake(dt,(_aF,),(1,))
  _jz[F]=cute.compile(_En(stage,bt,early),fake(BFloat16,(_aF,rows),(rows,1))if bt else full(BFloat16),full(Float32),full(BFloat16),full(Float32),None,vec(BFloat16),vec(BFloat16),vec(Float32),vec(Float32),Float32(_ai),Float32(_at),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options=_b6)
 return _jz[F]
class _Eo:
 ens=False
 spread=0
 pv2_early=False
 def __init__(self,stage:int):
  self.input_scale=stage==2
  self.sliced=False
  self.floor=False
 @cute.jit
 def __call__(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mRs:Optional[cute.Tensor],mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32,stream):
  self.kernel(mB,mS,mO,mNS,mRs,mPostW,mPreW,mA,mBe,post_eps,pre_eps).launch(grid=[_a,mS.shape[0],1],block=[_c,1,1],cluster=[_a,1,1],stream=stream,use_pdl=True,**({"smem":self.spread}if const_expr(self.spread)else{}))
 @cute.kernel
 def kernel(self,mB:cute.Tensor,mS:cute.Tensor,mO:cute.Tensor,mNS:cute.Tensor,mRs:Optional[cute.Tensor],mPostW:cute.Tensor,mPreW:cute.Tensor,mA:cute.Tensor,mBe:cute.Tensor,post_eps:Float32,pre_eps:Float32):
  F,_,_=cute.arch.thread_idx()
  k,ah,_=cute.arch.block_idx()
  aj=cute.arch.lane_idx()
  al=cute.arch.make_warp_uniform(cute.arch.warp_idx())
  Z=cutlass.utils.SmemAllocator()
  az=Z.allocate_tensor(Float32,cute.make_layout((_c//32,2)),byte_alignment=16)
  Q=Z.allocate_tensor(Float32,cute.make_layout((_a,)),byte_alignment=16)
  aO=Z.allocate_tensor(Int64,cute.make_layout((2,)),byte_alignment=8)
  I=Z.allocate_tensor(Float32,cute.make_layout((_a,)),byte_alignment=16)
  ap=Int32(I.iterator.toint())
  ae=Int32(Q.iterator.toint())
  O=Int32(aO.iterator.toint())
  Y=cute.make_copy_atom(CopyG2ROp(),BFloat16,num_bits_per_copy=128)
  ak=cute.make_copy_atom(CopyG2ROp(),Float32,num_bits_per_copy=128)
  aL=cute.make_copy_atom(CopyR2GOp(),BFloat16,num_bits_per_copy=128)
  aA=cute.make_copy_atom(CopyR2GOp(),Float32,num_bits_per_copy=128,store_cache_mode=StoreCacheMode.STREAMING)
  gB,gS,gO,aG=mB[ah,None],mS[ah,None],mO[ah,None],mNS[ah,None]
  q=k*_iF+F
  if const_expr(self.pv2_early):
   cute.arch.griddepcontrol_launch_dependents()
  _H()
  if F==0:
   _hO(O,4*_a)
   _hO(O+8,4*_a)
  _l0()
  rS=cute.make_rmem_tensor((4,2),Float32)
  rA=cute.make_rmem_tensor((4,2),Float32)
  au=cute.make_rmem_tensor((4,2),Float32)
  ax=cute.make_rmem_tensor((8,),BFloat16)
  am=cute.make_rmem_tensor((8,),BFloat16)
  for h in cutlass.range_constexpr(2):
   cute.copy(ak,cute.local_tile(gS,(4,),(2*q+h,)),rS[None,h])
   cute.copy(ak,cute.local_tile(mA,(4,),(2*q+h,)),rA[None,h])
   cute.copy(ak,cute.local_tile(mBe,(4,),(2*q+h,)),au[None,h])
  cute.copy(Y,cute.local_tile(mPreW,(8,),(q,)),ax)
  if const_expr(self.input_scale):
   cute.copy(Y,cute.local_tile(mPostW,(8,),(q,)),am)
  aI=False
  rN=cute.make_rmem_tensor((4,2),Float32)
  _n6()
  if const_expr(self.sliced):
   if k!=0:
    N=Float32(0.0)
    for j in cutlass.range_constexpr(8):
     ns=_d6(rS[j%4,j//4],rA[j%4,j//4],au[j%4,j//4],BFloat16(0.0),Float32(1.0))
     rN[j%4,j//4]=ns
     N=_cJ(ns,ns,N)
    aB=self._bsum(az,N,1,aj,al)
    if F<_a:
     _jB(_d3(ae+4*k,F),aB,_d3(O,F))
  cute.arch.griddepcontrol_wait()
  if const_expr(not self.pv2_early):
   cute.arch.griddepcontrol_launch_dependents()
  if const_expr(self.sliced):
   go=k==0
  else:
   go=k<_a
  if go:
   rV=cute.make_rmem_tensor((8,),BFloat16)
   N=Float32(0.0)
   if const_expr(not self.floor):
    cute.copy(Y,cute.local_tile(gB,(8,),(q,)),rV)
    if const_expr(self.input_scale):
     for j in cutlass.range_constexpr(8):
      rV[j]=_eQ(rV[j].to(Float32),am[j].to(Float32)).to(BFloat16)
    if const_expr(aI):
     rF=cute.make_rmem_tensor((8,_a),BFloat16)
     for m in cutlass.range_constexpr(_a):
      cute.copy(Y,cute.local_tile(gB,(8,),(m*_iF+F,)),rF[None,m])
     for m in cutlass.range_constexpr(_a):
      for j in cutlass.range_constexpr(8):
       v=rF[j,m].to(Float32)
       if const_expr(self.input_scale):
        v=_eQ(v,rPostF[j,m].to(Float32)).to(BFloat16).to(Float32)
       N=_cJ(v,v,N)
    else:
     for j in cutlass.range_constexpr(8):
      v=rV[j].to(Float32)
      N=_cJ(v,v,N)
   aM=self._bsum(az,N,0,aj,al)
   if F<_a:
    _jB(_d3(ap+4*k,F),aM,_d3(O+8,F))
   _jy(O+8)
   aC=(((I[0]+I[1])+(I[2]+I[3]))+((I[4]+I[5])+(I[6]+I[7])))
   aK=cute.math.rsqrt(aC*Float32(1.0/_aF)+post_eps,fastmath=True)
   N=Float32(0.0)
   for j in cutlass.range_constexpr(8):
    if const_expr(self.floor):
     ns=rS[j%4,j//4]
    else:
     ns=_d6(rS[j%4,j//4],rA[j%4,j//4],au[j%4,j//4],rV[j],aK)
    rN[j%4,j//4]=ns
    N=_cJ(ns,ns,N)
   if const_expr(self.ens):
    for h in cutlass.range_constexpr(2):
     cute.copy(aA,rN[None,h],cute.local_tile(aG,(4,),(2*q+h,)))
   aB=self._bsum(az,N,1,aj,al)
   if F<_a:
    _jB(_d3(ae+4*k,F),aB,_d3(O,F))
  _jy(O)
  aF=((Q[0]+Q[1])+(Q[2]+Q[3]))+((Q[4]+Q[5])+(Q[6]+Q[7]))
  an=cute.math.rsqrt(aF*Float32(1.0/_aF)+pre_eps,fastmath=True)
  if const_expr(not self.ens):
   for h in cutlass.range_constexpr(2):
    cute.copy(aA,rN[None,h],cute.local_tile(aG,(4,),(2*q+h,)))
  rO=cute.make_rmem_tensor((8,),BFloat16)
  for j in cutlass.range_constexpr(8):
   rO[j]=(rN[j%4,j//4]*an*ax[j].to(Float32)).to(BFloat16)
  cute.copy(aL,rO,cute.local_tile(gO,(8,),(q,)))
  if const_expr(mRs is not None):
   if k==0:
    if F==0:
     mRs[ah]=an
 @cute.jit
 def _bsum(self,red:cute.Tensor,acc:Float32,slot:cutlass.Constexpr,lane:Int32,warp:Int32):
  acc=cute.arch.warp_reduction_sum(acc)
  if lane==0:
   red[warp,slot]=acc
  cute.arch.barrier()
  return(red[0,slot]+red[1,slot])+(red[2,slot]+red[3,slot])
_jA={}
def _CT(stage:int,router:bool,ens:bool=False,spread:int=0,early:bool=False):
 F=(stage,router,ens,spread,early)
 if F not in _jA:
  n=cute.sym_int()
  def fake(dt,shape,stride):
   return cute.runtime.make_fake_tensor(dt,shape,stride=stride,assumed_align=16)
  def full(dt):
   return fake(dt,(n,_aF),(_aF,1))
  def vec(dt):
   return fake(dt,(_aF,),(1,))
  I=_Eo(stage)
  if spread:
   I.spread=spread
  if ens:
   I.ens=ens
  if early:
   I.pv2_early=True
  _jA[F]=cute.compile(I,full(BFloat16),full(Float32),full(BFloat16),full(Float32),fake(Float32,(n,),(1,))if router else None,vec(BFloat16),vec(BFloat16),vec(Float32),vec(Float32),Float32(_ai),Float32(_at),cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options=_b6)
 return _jA[F]
@dsl_user_op
def _vT(ptr:cute.Pointer,*,loc=None,ip=None):
 F=_r(llvm.StructType.get_literal([_gl_T.f32()]*4),[ptr.toint(loc=loc,ip=ip).ir_value()],"ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];","=f,=f,=f,=f,l",side_effects=True)
 return[Float32(llvm.extractvalue(_gl_T.f32(),F,[i],loc=loc,ip=ip))for i in range(4)]
import re
class _Ew(TypedDict):
 qkv_gate:torch.Tensor
 o:torch.Tensor
 attn_residual_gate:torch.Tensor
 pre_ffn_norm:torch.Tensor
 router:torch.Tensor
 router_bias:torch.Tensor
 pooler:torch.Tensor
 pre_expert_norm:torch.Tensor
 w13:torch.Tensor
 w13_sf:torch.Tensor
 w13_gs:torch.Tensor
 w2:torch.Tensor
 w2_sf:torch.Tensor
 w2_gs:torch.Tensor
 post_expert_norm:torch.Tensor
 unpooler:torch.Tensor
 post_ffn_norm:torch.Tensor
 ffn_residual_gate:torch.Tensor
 next_pre_attn_norm:torch.Tensor
class _El(TypedDict):
 batch:int
 q_len:int
 tokens:int
 hidden:int
 num_q_heads:int
 num_kv_heads:int
 head_dim:int
 page_size:int
 window:int
 rope_theta:float
 qk_scale_factor:float
 sm_scale:float
 kv_scale:float
 n_experts:int
 top_k:int
 local_experts:int
class _Ev(TypedDict):
 stream:torch.Tensor
 attn_input:torch.Tensor
 k_cache:torch.Tensor
 v_cache:torch.Tensor
 positions:torch.Tensor
 cache_loc:torch.Tensor
 cache_seqlens:torch.Tensor
 cu_seqlens_q:torch.Tensor
 scheduler_metadata:torch.Tensor|None
 k_scale:torch.Tensor
 v_scale:torch.Tensor
 page_table:torch.Tensor
 seq_lens:torch.Tensor
 local_start:torch.Tensor
 config:_El
_se={"qkv_gate":(2304,8192),"o":(8192,1024),"router":(256,8192),"pooler":(4096,8192),"unpooler":(8192,4096)}
_pt=("qkv_gate","o","router","pooler","unpooler")
_rf=((1,80000,"sliding",1,"fixed",1),(1,80000,"full",1,"fixed",1),(16,80000,"sliding",1,"agentic",1),(16,80000,"full",1,"agentic",1),(32,80000,"sliding",1,"agentic",1),(32,80000,"full",1,"agentic",1),(1,80000,"sliding",8,"fixed",1),(1,80000,"full",8,"fixed",1),(16,80000,"sliding",8,"agentic",1),(16,80000,"full",8,"agentic",1),(32,80000,"sliding",8,"agentic",1),(32,80000,"full",8,"agentic",1),(1,10,"sliding",1,"fixed",64),(1,3000,"full",1,"fixed",64),(8,2047,"sliding",1,"fixed",64),(9,5000,"sliding",1,"mixed",1),(3,6000,"full",8,"fixed",64),(5,5000,"sliding",8,"mixed",1),(33,20000,"full",1,"mixed",1),(2,300000,"sliding",8,"fixed",64),(1,1048576,"full",8,"fixed",64),(4,7000,"sliding",8,"fixed",1),(1,80000,"full",1,"fixed",1),(4,6000,"sliding",8,"fixed",64),(16,20000,"full",1,"mixed",1),)
_rG=("d1s","d1f","d16s","d16f","d32s","d32f","v1s","v1f","v16s","v16f","v32s","v32f","v8s")
_qA={"vo":_Eq}
_gp={("o",128)}
def _Ed(batch,layer,q_len,page):
 I,F,d=_ab
 return dict(batch=batch,q_len=q_len,num_q_heads=I,num_kv_heads=F,head_dim=d,page_size=page,window=2048 if layer=="sliding"else 0)
def _Ee(data):
 return data["config"]["tokens"],_D7(data)
def _pu():
 return sorted({F*I for F,_,_,I,_,_ in _rf})
def _v0(layer,m):
 n=_a2 if layer=="unpooler"and m<=_a else _se[layer][0]
 if(layer,m)in _h_:
  return layer,m,n,"scored",m
 if layer=="router":
  return layer,m,n,"rz",32 if m<=32 else 128 if m<=128 else 256
 for Q,N,F,I in _Dm(layer,n):
  if Q<=m<=N:
   if F not in("oob","sk2","o32","near","m"):
    raise KeyError(f"bf16_proj route {F} for ({layer}, m {m}) is not in the layer's build")
   return layer,m,n,F,I
 raise KeyError(f"bf16_proj has no route for ({layer}, m {m})")
def _yz(route,w,built):
 if route in built:
  return built[route]
 F,m,n,N,I=route
 k=_se[F][1]
 if N=="scored":
  r=_h_[(F,m)](w[F],m=m,n=n,k=k)
  if r is None:
   raise RuntimeError(f"bf16_proj ({F}, m {m}): the lossless packer rejected these weights, and the layer "f"keeps no silent fallback")
 elif N=="oob":
  base=_lU.get((F,I),_h_[(F,I)])(w[F],m=I,n=n,k=k)
  if base is None:
   raise RuntimeError(f"bf16_proj ({F}, m {I}): the lossless packer rejected these weights")
  def r(x,base=base):
   return base(x)[:x.shape[0]]
 elif N=="m":
  r=_lU.get((F,I),_h_[(F,I)])(w[F],m=m,n=n,k=k)
  if r is None:
   raise RuntimeError(f"bf16_proj ({F}, m {m}): the m {I} builder rejected these weights")
 elif N=="sk2":
  r=_Ag(f"{F}_m016",w[F])
 elif N=="o32":
  r=_Af(w[F])
 elif N=="near":
  r=_CE(w[F],n,k,_tt(F,m,I))
 else:
  if"rz_pack"not in built:
   built["rz_pack"]=_q6(w["router"]).view(-1).view(torch.uint8)
  r=_AT(built["rz_pack"],I)
 built[route]=r
 return r
def _yB(tokens,w,built):
 F=("router_fp32",tokens)
 if F not in built:
  built[F]=(_oi[tokens](w["router"])if tokens in _oi else _Bp(w["router"],tokens))
 return built[F]
class _Ec:
 def __init__(self,tokens):
  self.tokens=tokens
 @cute.jit
 def __call__(self,w:cute.Tensor,x:cute.Tensor,rs:cute.Tensor,wn:cute.Tensor,y:cute.Tensor,stream:cuda.CUstream):
  self.kernel(w,x,rs,wn,y).launch(use_pdl=True,grid=(128,1,1),block=(256,1,1),min_blocks_per_mp=1,max_number_threads=(256,1,1),stream=stream)
 @cute.kernel
 def kernel(self,w:cute.Tensor,x:cute.Tensor,rs:cute.Tensor,wn:cute.Tensor,y:cute.Tensor):
  _H()
  F,_,_=cute.arch.thread_idx()
  Q,_,_=cute.arch.block_idx()
  I=2048
  wv=[[_dM(w.iterator+(Q*2+r)*8192+j*I+F*8+4*h,cutlass.Float32)for j in range(4)for h in range(2)]for r in range(2)]
  nv=[_lp(wn.iterator+j*I+F*8,4)for j in range(4)]
  cute.arch.griddepcontrol_wait()
  cute.arch.griddepcontrol_launch_dependents()
  Y=utils.SmemAllocator().allocate_tensor(cutlass.Float32,cute.make_layout(16*self.tokens))
  sv=[_dM(x.iterator+j*I+F*8+4*h,cutlass.Float32)for j in range(4)for h in range(2)]
  for t in cutlass.range_constexpr(self.tokens):
   ah=([_dM(x.iterator+(t+1)*8192+j*I+F*8+4*h,cutlass.Float32)for j in range(4)for h in range(2)]if t+1<self.tokens else None)
   rr=rs[t]
   N=[_fD(0.0)]*2
   for j in cutlass.range_constexpr(4):
    for e in cutlass.range_constexpr(8):
     nw=nv[j][e//2]
     xe=_v1(sv[2*j+e//4][e%4],rr,nw<<16 if e%2==0 else nw&0xFFFF0000)
     for r in cutlass.range_constexpr(2):
      N[r]=_kK(wv[r][2*j+e//4][e%4],xe,N[r])
   for o in cutlass.range_constexpr(5):
    N=[a+cute.arch.shuffle_sync_bfly(a,offset=16>>o)for a in N]
   if F%32==0:
    for r in cutlass.range_constexpr(2):
     Y[(t*8+F//32)*2+r]=N[r]
   sv=ah
  cute.arch.sync_threads()
  if F<2*self.tokens:
   v=_fD(0.0)
   for q in cutlass.range_constexpr(8):
    v=v+Y[((F//2)*8+q)*2+F%2]
   y[F//2,Q*2+F%2]=v
def _yA(tokens):
 return cute.compile(_Ec(tokens),_R(cutlass.Float32,(256,8192)),_R(cutlass.Float32,(tokens,8192)),_R(cutlass.Float32,(tokens,)),_R(cutlass.BFloat16,(8192,)),_R(cutlass.Float32,(tokens,256)),cuda.CUstream(0))
def _Bp(weight,tokens):
 _ri(weight)
 w=weight.contiguous()
 y=torch.empty((tokens,256),dtype=torch.float32,device=w.device)
 fn=_yA(tokens)
 cw,cy=from_dlpack(w,assumed_align=16),from_dlpack(y,assumed_align=16)
 def runner(s,rstd,wn):
  fn(cw,from_dlpack(s,assumed_align=16),from_dlpack(rstd,assumed_align=4),from_dlpack(wn,assumed_align=16),cy,_cM())
  return y
 runner.held=(w,y)
 return runner
def _qD(layer):
 def hook():
  for F in(True,False):
   _s0(layer,_gO[layer][4],F)
 return hook
def _gY(layer,m,n,k):
 def hook():
  for I,F in _vV(layer,m,n,k):
   cute.compile(I,*F,**({"options":_gk}if(layer,m)==("unpooler",8)else{}))
 return hook
def _zM(calls):
 def hook():
  for I,F in calls():
   cute.compile(I,*F)
 return hook
def _tc(m):
 def hook():
  I,F=dict(zip(_he,_zf()))[m]
  cute.compile(I,*F)
 return hook
def _fs(layer,m):
 def hook():
  n,k=_lo[layer]
  _h4(*(_la(m,n,k)if(layer,m)==("unpooler",128)else _i3(layer,m,n,k)))
 return hook
_qC={("qkv_gate",1):_qD("qkv_gate"),("unpooler",1):_qD("unpooler"),("o",1):_o_m001_compile_all,("pooler",1):_pooler_m001_compile_all,("router",1):_zM(_xo),("qkv_gate",8):_qkv_gate_m008_compile_all,("o",8):_o_m008s_compile_all,("router",8):_router_r008e_compile_all,("pooler",8):_pooler_m008_compile_all,("unpooler",8):_gY("unpooler",8,1024,4096),("qkv_gate",16):_fs("qkv_gate",16),("o",16):_o_m016_compile_all,("router",16):_router_r016e_compile_all,("pooler",16):_pooler_m016_compile_all,("unpooler",16):_g16_up_compile_all,("qkv_gate",32):_fs("qkv_gate",32),("o",32):_o32y_compile_all,("router",32):_router_r032e_compile_all,("pooler",32):_fs("pooler",32),("unpooler",32):_g16_up_compile_all,("qkv_gate",128):_gY("qkv_gate",128,2304,8192),("o",128):_gY("o",128,8192,1024),("router",128):_tc(128),("pooler",128):_gY("pooler",128,4096,8192),("unpooler",128):_fs("unpooler",128),("qkv_gate",256):_u2,("o",256):_gY("o",256,8192,1024),("router",256):_tc(256),("unpooler",256):_gY("unpooler",256,8192,4096),}
_qB={("unpooler",32):_fs("unpooler",32),("pooler",16):_fs("pooler",16)}
_xJ=re.compile(r"^_\w*compile_all$")
def _xK(route):
 F,m,n,I,N=route
 if I in("scored","oob"):
  O=(_qB[(F,N)]if I=="oob"and(F,N)in _lU else _qC[(F,N)])
  if not _xJ.match(O.__name__):
   O()
 elif I=="m":
  for Y,Q in _vV(F,m,n,_se[F][1]):
   cute.compile(Y,*Q,**({"options":_gk}if F=="unpooler"else{}))
 elif I=="sk2":
  for V in(True,False):
   _pY(f"{F}_m016",V)
 elif I=="o32":
  _pX()
 elif I=="near":
  _sI(_tt(F,m,N))
 else:
  _q0(N)
_rH=((1,1,"d1",_Ca,_DU),(2,_dr,"v1",lambda st:{"b1":_u7(st)},_xS),(10,24,"d16",_A7,_vG),(25,64,"d32",_Bg,_vO),(65,192,"v16",_sn,_v3),(193,384,"v32",_BF,_DI),(385,512,"v16",_sn,_v3),)
def _na(tokens):
 for Q,O,I,N,F in _rH:
  if Q<=tokens<=O:
   return I,N,F
 raise KeyError(f"moe_w4a16 has no cell for {tokens} tokens in the layer's build")
def _AI(w):
 F={k:w[k][:_l].contiguous()for k in("w13","w13_sf","w13_gs","w2","w2_sf","w2_gs")}
 N=(F["w13_gs"].float()*128.0).contiguous()
 Q=(F["w2_gs"].float()*128.0).contiguous()
 I=(w["post_expert_norm"].float()+1.0).contiguous()
 O,ae=_zO(F["w13"],F["w13_sf"],gated=True)
 aj,ak=_zO(F["w2"],F["w2_sf"],gated=False)
 V,Y=_td(F["w13"],F["w13_sf"],gated=True)
 ag,ah=_td(F["w2"],F["w2_sf"],gated=False)
 Z={"w13q":O.reshape(-1),"w13s":ae.reshape(-1),"gs13":N,"w2q":aj.reshape(-1),"w2s":ak.reshape(-1),"gs2":Q,"norm_w":I,"mx":{"w13q":V.reshape(-1),"w13s":Y.reshape(-1),"gs13":N,"w2q":ag.reshape(-1),"w2s":ah.reshape(-1),"gs2":Q,"norm_w":I}}
 Z["ab"]=_B3(Z["mx"],_B4(O.device))
 return Z
def _mo():
 _DS()
 hq,ag,d=_ab
 N={}
 for Q in _rG:
  I,F,Y,O,V=_xq[Q]
  Z=dict(batch=Y,q_len=I,num_q_heads=hq,num_kv_heads=ag,head_dim=d,page_size=1,window=F)
  ae=_ce_CELLS[Q][1]if V=="cell"else _qA[V](I,F,Z,O)
  N[_o_(Z,O)]=ae
 return N
def _sf(tokens):
 return(_tb(1,tokens,bt=("o",tokens)in _gp,router=tokens<=_a,early=(1,tokens)in _m9),None,_m7(tokens,("pooler",tokens)in _gp),_tb(2,tokens,bcols=_a2 if tokens<=_a else _aF,early=(2,tokens)in _m9))
def _xL(w):
 def coefficients(gate):
  z=gate.float()/0.3
  F=torch.sigmoid(z)
  I=torch.sqrt(torch.clamp(torch.sigmoid(-z)*(1.0+F),min=1e-3))
  return I.contiguous(),F.contiguous()
 def one_plus(v):
  return(v.float()+1.0).to(torch.bfloat16).contiguous()
 F,N=coefficients(w["attn_residual_gate"])
 I,O=coefficients(w["ffn_residual_gate"])
 return{"alpha1":F,"beta1":N,"alpha2":I,"beta2":O,"pre_ffn":one_plus(w["pre_ffn_norm"]),"post_ffn":one_plus(w["post_ffn_norm"]),"next_pre_attn":one_plus(w["next_pre_attn_norm"]),"pre_expert":one_plus(w["pre_expert_norm"]),"router_bias":w["router_bias"].float().contiguous()}
class _uf:
 def __init__(self,tokens,w,gw,built,moe,layer):
  self.tokens=tokens
  self.layer=layer
  self.w=w
  self.gw=gw
  self.built=built
  F=w["qkv_gate"].device
  self.fp32_router=tokens<=_a
  self.qkv,self.o,self.router,self.pooler,self.unpooler=(_yB(tokens,w,built)if layer=="router"and self.fp32_router else None if(tokens,layer)in _of else _yz(_v0(layer,tokens),w,built)for layer in _pt)
  N,_,I=_na(tokens)
  self.moe_call,self.moe=I,moe
  self.b1,self.rt,self.pn,self.b2=_sf(tokens)
  if tokens==8 and layer=="sliding"and self.b2 is _lv():
   self.b2=_lv(True)
  self.o_t=("o",tokens)in _gp
  self.pooler_t=("pooler",tokens)in _gp
  self.s1=torch.empty((tokens,_aF),dtype=torch.float32,device=F)
  self.h=torch.empty((tokens,_aF),dtype=torch.bfloat16,device=F)
  self.rs=torch.empty((tokens,),dtype=torch.float32,device=F)if self.fp32_router else None
  self.wts=torch.empty((tokens,_a),dtype=torch.float32,device=F)
  self.local=torch.empty((tokens,_a),dtype=torch.int32,device=F)
  self.x=torch.empty((tokens,_o),dtype=torch.bfloat16,device=F)
  self.g1=_DG(w,gw,built)if tokens==1 else None
  if tokens==8 and layer=="sliding":
   if"p_v1s OCVS o"not in built:
    built["p_v1s OCVS o"]=_rT(w["o"][:_nv],8,_iB,cls=_xN)
   if built["p_v1s OCVS o"]is None:
    raise RuntimeError("p_v1s OCVS: o_m008s's packer rejected v1s's o weights")
   self.o=built["p_v1s OCVS o"]
 def boundary1(self,a,stream):
  F=self.gw
  self.b1(a.t()if self.o_t else a,stream,self.h,self.s1,self.rs,F["pre_ffn"],F["pre_ffn"],F["alpha1"],F["beta1"],1e-8,1e-5)
 def route_norm(self,logits,local_start,experts,p):
  self.pn(logits,self.gw["router_bias"],experts,self.wts,self.local,local_start,p.t()if self.pooler_t else p,self.gw["pre_expert"],self.x,1e-5)
 def experts(self):
  return self.moe_call({"hidden_states":self.x,"topk_ids":self.local,"topk_weights":self.wts},self.moe)
 def boundary2(self,f,out,s2):
  F=self.gw
  self.b2(f,self.s1,out,s2,None,F["post_ffn"],F["next_pre_attn"],F["alpha2"],F["beta2"],1e-8,1e-5)
def _DH(tokens):
 return _v1_b1_front_call if 2<=tokens<=_dr else None
_be={}
def _xM(attend,st):
 F=_be.get((st.tokens,st.layer))
 if F is not None:
  return F(attend,st)
 tokens=st.tokens
 def run(data):
  O=data["stream"].device
  Y=st.qkv(data["attn_input"])
  V=attend({**data,"qkv":Y}).view(tokens,_a2)
  st.boundary1(st.o(V),data["stream"])
  F=torch.empty((tokens,_a),dtype=torch.int32,device=O)
  I=st.router(st.s1,st.rs,st.gw["pre_ffn"])if st.fp32_router else st.router(st.h)
  N=_DH(tokens)
  if N is not None:
   f=st.unpooler(N(st.pooler(st.h),I,st.gw["router_bias"],data["local_start"],st.gw["pre_expert"],F,st.moe))
  else:
   st.route_norm(I,data["local_start"],F,st.pooler(st.h))
   f=st.unpooler(st.experts())
  Q=torch.empty((tokens,_aF),dtype=torch.bfloat16,device=O)
  Z=torch.empty((tokens,_aF),dtype=torch.float32,device=O)
  st.boundary2(f,Q,Z)
  return Q,Z,F
 return run
def prepare(weights):
 w={Z:t.contiguous()for Z,t in weights.items()}
 ap=w["qkv_gate"].device
 with torch.cuda.device(ap):
  F=_mo()
  _AY()
  gw=_xL(w)
  ah=_AI(w)
  for Z,al in sorted({_na(t)[:2]for t in _pu()},key=lambda c:c[0]):
   ah[Z]=al(ah)
  ag,O,aj={},{},{}
  for ae,an,N,Y,ak,V in _rf:
   am=_Ed(ae,N,Y,V)
   I,Q=ae*Y,_o_(am,_vS(an,ak,Y,V))
   if V==1 and Q not in F:
    raise KeyError(f"muse_decode_layer: no attention plan for {Q}")
   if(I,N)not in O:
    O[(I,N)]=_uf(I,w,gw,ag,ah,N)
   aj[(I,Q)]=_xM(F[Q]if V==1 else _bk,O[(I,N)])
  torch.cuda.synchronize()
 gc.collect()
 return{"plans":aj,"stages":O,"moe":ah,"glue":gw,"bf16":ag,"w":w,"attention":F}
def kernel_fn(data,state):
 I=_Ee(data)
 F=state["plans"].get(I)
 if F is None:
  F=_Bo(data,state,I)
 return F(data)
def _Bo(data,state,key):
 F,O=key
 N=data["config"]
 if torch.cuda.is_current_stream_capturing():
  raise RuntimeError(f"muse_decode_layer: T {F}, attention {O}: first call inside a CUDA graph capture; "f"call it once eagerly first")
 if N["q_len"]not in(1,8):
  raise NotImplementedError(f"muse_decode_layer: attention runs q_len 1 or 8, not {N['q_len']}")
 I="sliding"if N["window"]else"full"
 with torch.cuda.device(data["stream"].device):
  V,Z,_=_na(F)
  if V not in state["moe"]:
   state["moe"][V]=Z(state["moe"])
  st=state["stages"].get((F,I))
  if st is None:
   st=state["stages"][(F,I)]=_uf(F,state["w"],state["glue"],state["bf16"],state["moe"],I)
  Q=state["attention"].get(O)if N["page_size"]==1 else None
  Y=state["plans"][key]=_xM(Q or _bk,st)
 return Y
def _ly_compile_all():
 _mo()
 I={_v0(F,t)for t in _pu()for F in _pt if not(F=="router"and t<=_a)and(t,F)not in _of}
 for N in sorted(I,key=repr):
  _xK(N)
 _Cq()
 for t in _pu():
  _sf(t)
 _lv(True)
 _g256_compile_all()
_m9={(1,1),(1,8),(1,16),(1,32),(2,1),(2,8),(2,16),(2,128)}
_vW={(2,1),(1,1),(2,16),(1,8),(1,32)}
_m_=""
_vY={(1,8),(2,16),(2,32),(1,32),(1,16)}
_lH=set()
_lH.add((2,32))
_lH.add((2,16))
_sj={(1,16):100*1024,(2,16):100*1024}
_vX={(1,128)}
_ps=set()
_vZ={8}
def _tb(stage,tokens,bcols=_aF,bt=False,router=False,early=False):
 if _m_=="bd":
  return _tF(stage,bcols,router,fl_threads=_rF(tokens)[0],bt_rows=tokens if bt else 0)
 if _m_=="cl"and not bt:
  return _tF(stage,bcols,router,floor=True)
 if stage==2 and tokens in _vZ:
  return _lv()
 if(stage,tokens)in _vX:
  return _CS(stage,tokens,bt,(stage,tokens)in _ps)
 if(stage,tokens)in _vY and not bt:
  return _CT(stage,router,ens=(stage,tokens)in _lH,spread=_sj.get((stage,tokens),0),early=(stage,tokens)==(1,8))
 if(stage,tokens)in _vW and not bt:
  return _tF(stage,bcols,router)
 return _C9(stage,tokens,bcols=bcols,bt=bt,router=router,early=early)
def _xG(attend,st):
 tokens=st.tokens
 if not hasattr(st,"g8_rp"):
  st.g8_rp=(_Bk(st.pooler,st.router),_g8_rp_compile_all()["main"])
 rp,rpfn=st.g8_rp
 def run(data):
  I=data["stream"].device
  V=st.qkv(data["attn_input"])
  Q=attend({**data,"qkv":V}).view(tokens,_a2)
  F=torch.empty((tokens,_a),dtype=torch.int32,device=I)
  st.boundary1(st.o(Q),data["stream"])
  p,O=rp(st.h,st.s1,st.rs,st.gw["pre_ffn"])
  f=st.unpooler(_v1_b1_front_call(p,O,st.gw["router_bias"],data["local_start"],st.gw["pre_expert"],F,st.moe,rpfn,rp.ticket))
  N=torch.empty((tokens,_aF),dtype=torch.bfloat16,device=I)
  Y=torch.empty((tokens,_aF),dtype=torch.float32,device=I)
  st.boundary2(f,N,Y)
  return N,Y,F
 return run
_be[(8,"sliding")]=_xG
_be[(8,"full")]=_xG
def _ks(attend,st):
 tokens=st.tokens
 _iE.get(tokens,lambda:None)()
 moe=_jw.get(tokens,st.moe_call)
 F=_zh.get(tokens)
 rp=F(st)if F is not None else None
 def run(data):
  I=data["stream"].device
  V=st.qkv(data["attn_input"])
  Q=attend({**data,"qkv":V}).view(tokens,_a2)
  F=torch.empty((tokens,_a),dtype=torch.int32,device=I)
  st.boundary1(st.o(Q),data["stream"])
  if rp is None:
   N=st.router(st.h)
   st.route_norm(N,data["local_start"],F,st.pooler(st.h))
  else:
   rp(data,F)
  f=st.unpooler(moe({"hidden_states":st.x,"topk_ids":st.local,"topk_weights":st.wts},st.moe))
  O=torch.empty((tokens,_aF),dtype=torch.bfloat16,device=I)
  Y=torch.empty((tokens,_aF),dtype=torch.float32,device=I)
  st.boundary2(f,O,Y)
  return O,Y,F
 return run
_jw={}
_iE={}
_zh={}
_be={**_be,(16,"sliding"):_ks,(16,"full"):_ks,(32,"sliding"):_ks}
_jw={**_jw,16:_AB}
_iE={**_iE,16:_g16_d16_compile_all}
_jw={**_jw,32:_AC}
_iE={**_iE,32:_g16_d32_compile_all}
_s9=1<<22
@qkv_gate_m128_dsl_user_op
def _C4(c,n,*,loc=None,ip=None):
 _P('{ .reg .pred p; .reg .b32 v, k; mov.b32 k, 0; W${:uid}: ld.acquire.gpu.global.u32 v, [$0]; ''setp.ge.u32 p, v, $1; @p bra D${:uid}; add.u32 k, k, 1; setp.lt.u32 p, k, '+str(_s9)+'; @p bra W${:uid}; trap; D${:uid}: st.relaxed.gpu.global.u32 [$0], 0; }','l,r,~{memory}',c,cutlass.Uint32(n),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _AE(a,*,loc=None,ip=None):
 _P('discard.global.L2 [$0], 128;','l,~{memory}',a,loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _re(a,x,y,bf,*,loc=None,ip=None):
 if bf:
  _P('{ .reg .b32 h; cvt.rn.bf16x2.f32 h, $2, $1; st.global.b32 [$0], h; }','l,f,f,~{memory}',a,x,y,loc=loc,ip=ip)
 else:
  _P('st.global.v2.f32 [$0], {$1, $2};','l,f,f,~{memory}',a,x,y,loc=loc,ip=ip)
class _uc(_xI):
 wt=True
def _AH(pw,rw):
 F=rw.to(torch.bfloat16)
 I=(rw-F.float()).to(torch.bfloat16)
 w=torch.cat((pw.view(32,128,8192),F.view(32,8,8192),I.view(32,8,8192)),1)
 t=w.view(32,144,128,8,8).permute(0,2,1,3,4)
 r=torch.arange(144,device=w.device)[:,None]
 return t[:,:,r,torch.arange(8,device=w.device)^(r&7)].contiguous().view(-1).view(torch.uint8)
def _Cl():
 return(_R(cutlass.Uint8,(4608*16384,)),_R(cutlass.BFloat16,(256,8192)),_R(cutlass.BFloat16,(256,4096)),_R(cutlass.Float32,(256,256)),_R(cutlass.Float32,(128*2*6144,)),_R(cutlass.Int32,(256,)),cuda.CUstream(0))
def _g256_compile_all():
 cute.compile(_xF(),*_Cl())
 _m7(256,False,_uc)
def _ue(attend,st):
 w,gw=st.w,st.gw
 dev=w["pooler"].device
 F=st.built.get("g256_rpw")
 if F is None:
  F=st.built["g256_rpw"]=(_AH(w["pooler"],w["router"]),torch.empty(128*2*6144,dtype=torch.float32,device=dev),torch.zeros(256,dtype=torch.int32,device=dev))
 p=torch.empty((256,4096),dtype=torch.bfloat16,device=dev)
 lg=torch.empty((256,256),dtype=torch.float32,device=dev)
 args=[from_dlpack(t,assumed_align=16)for t in(F[0],st.h,p,lg,F[1],F[2])]
 fn=cute.compile(_xF(),*args,_cM())
 rtpn=_m7(256,False,_uc)
 def run(data):
  I=data["stream"].device
  pass
  Q=st.qkv(data["attn_input"])
  O=attend({**data,"qkv":Q}).view(256,_a2)
  F=torch.empty((256,_a),dtype=torch.int32,device=I)
  st.boundary1(st.o(O),data["stream"])
  fn(*args,_cM())
  rtpn(lg,gw["router_bias"],F,st.wts,st.local,data["local_start"],p,gw["pre_expert"],st.x,1e-5)
  f=st.unpooler(st.experts())
  N=torch.empty((256,_aF),dtype=torch.bfloat16,device=I)
  V=torch.empty((256,_aF),dtype=torch.float32,device=I)
  st.boundary2(f,N,V)
  return N,V,F
 run.held=(F,p,lg)
 return run
_be={**_be,(256,"sliding"):_ue,(256,"full"):_ue}
_of={(256,"router"),(256,"pooler")}
def _DG(w,gw,built):
 if"g1"not in built:
  Q=_mu(w["unpooler"][:_a2].contiguous(),8)
  if Q is None:
   raise RuntimeError("g1: unpooler packing failed")
  F,ae,N,V=Q
  I=F.device
  n=_a2
  lo=F[:n*4096].view(n//8,8,16,4,4,16).permute(0,2,3,1,4,5)
  co=F[n*4096:].view(n//8,8,16,4,4,8).permute(0,2,3,1,4,5)
  F=torch.cat([lo.reshape(-1),co.reshape(-1)])
  Y=(N+1)//2*2
  ut=torch.zeros((_a2//8,Y,2),dtype=torch.int32,device=I)
  ut[:,:N]=ae[:_a2//8*N*2].view(-1,N,2)
  built["g1"]={"uw":F,"ut":ut.view(-1),"upmax":Y,"ub4":V,"bw":torch.cat([gw["alpha2"],gw["beta2"],gw["post_ffn"].float(),gw["next_pre_attn"].float()]).contiguous(),"cw":torch.zeros(4,dtype=torch.int32,device=I),"pt":torch.zeros(2*128*4,dtype=torch.float32,device=I),"mo":torch.zeros(_o,dtype=torch.bfloat16,device=I)}
  O=torch.zeros(_qw,dtype=torch.float32,device=I)
  Z=w["pre_ffn_norm"].float()+1.0
  O[:_lB]=(w["router"].float()*Z).view(256,512,16).permute(1,2,0).reshape(-1)
  O[_lB:_jM]=torch.cat([gw["alpha1"].float(),gw["beta1"].float(),Z])
  built["g1"].update(aux=O,x2=torch.zeros((2,_aF),dtype=torch.bfloat16,device=I),lg=O[_oK:_lD].view(1,256),s1=O[_lD:].view(1,_aF))
 return built["g1"]
def _xE(attend,st):
 def run(data):
  O=data["stream"].device
  V=st.qkv(data["attn_input"])
  N=attend({**data,"qkv":V}).view(1,_a2)
  F=torch.empty((1,_a),dtype=torch.int32,device=O)
  g=st.g1
  st.o(N,data["stream"].view(-1),g["aux"],g["x2"])
  p=st.pooler(g["x2"],g["aux"],st.moe["d1"]["ticket"])
  Q,Y=_zG(p,g["lg"],st.gw["router_bias"],data["local_start"],st.gw["pre_expert"],F,st.moe,g,g["s1"])
  return Q,Y,F
 return run
_be[(1,"sliding")]=_xE
_be[(1,"full")]=_xE
def _pd32_compile_all():
 if _ae:
  O,N,I,F=_i3("qkv_gate",32,*_lo["qkv_gate"])
  O.trig=1
  _h4(O,N,I,F)
def _Db(attend,st):
 if not hasattr(st,"pd32"):
  st.pd32=True
  _pd32_compile_all()
  if _ae:
   st.qkv=_eE("qkv_gate",32,st.w["qkv_gate"],1)
 return _ks(attend,st)
_be={**_be,(32,"sliding"):_Db}
def _pd16_compile_all():
 if _ae:
  O,N,I,F=_i3("qkv_gate",16,*_lo["qkv_gate"])
  O.trig=1
  _h4(O,N,I,F)
def _Da(attend,st):
 if not hasattr(st,"pd16"):
  st.pd16=True
  _pd16_compile_all()
  if _ae:
   st.qkv=_eE("qkv_gate",16,st.w["qkv_gate"],1)
 return _ks(attend,st)
_be={**_be,(16,"sliding"):_Da}
@qkv_gate_m128_dsl_user_op
def _AD(dst,src,bar,nbytes,*,loc=None,ip=None):
 _P('{ .reg .b16 m; mov.b16 m, 3; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes''.multicast::cluster [$0], [$1], $2, [$3], m; }','r,l,r,r,~{memory}',_e0(dst,loc,ip),src.toint(loc=loc,ip=ip),cutlass.Uint32(nbytes),_e0(bar,loc,ip),loc=loc,ip=ip)
@qkv_gate_m128_dsl_user_op
def _wB(bar,rank,*,loc=None,ip=None):
 _P('{ .reg .b32 r; mapa.shared::cluster.u32 r, $0, $1; mbarrier.arrive.shared::cluster.b64 _, [r]; }','r,r,~{memory}',_e0(bar,loc,ip),cutlass.Uint32(rank),loc=loc,ip=ip)
class _xF:
 NS=7
 NX=5
 XO=129024
 PB=24576
 @cute.jit
 def __call__(self,w:cute.Tensor,x:cute.Tensor,p:cute.Tensor,lg:cute.Tensor,ws:cute.Tensor,flg:cute.Tensor,stream:cuda.CUstream):
  F=qkv_gate_m256_tm
  I=F.create_tensor_map_tiled_from_view(x,(128,64),swizzle=F.TensorMapSwizzle.s128b,l2_promotion=F.TensorMapL2Promotion.l2_256b)
  self.kernel(I,w,p,lg,ws,flg).launch(use_pdl=True,grid=(128,1,1),block=(384,1,1),smem=self.XO+self.NX*16384+192,cluster=(2,1,1),stream=stream)
 @cute.kernel
 def kernel(self,tx:cutlass.GridConstant[qkv_gate_m256_tm.TensorMap],w:cute.Tensor,p:cute.Tensor,lg:cute.Tensor,ws:cute.Tensor,flg:cute.Tensor):
  cute.arch.griddepcontrol_launch_dependents()
  Y,NX,XO,PB=self.NS,self.NX,self.XO,self.PB
  t,_,_=cute.arch.thread_idx()
  b,_,_=cute.arch.block_idx()
  sm=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024)
  O=cute.recast_ptr(sm+XO+NX*16384,dtype=cutlass.Uint64)
  Z=O+Y
  ae=O+2*Y
  ag=O+2*Y+NX
  mt=b%2
  kh=(b//2)%2
  wt=b//4
  g=t//128
  N=t%128
  if t==0:
   for s in cutlass.range_constexpr(Y):
    cute.arch.mbarrier_init(O+s,1)
    cute.arch.mbarrier_init(Z+s,4)
   for s in cutlass.range_constexpr(NX):
    cute.arch.mbarrier_init(ae+s,1)
    cute.arch.mbarrier_init(ag+s,2)
   cute.arch.mbarrier_init_fence()
  cute.arch.cluster_arrive_relaxed()
  cute.arch.cluster_wait()
  if g==2:
   cute.arch.setmaxregister_decrease(40)
   if N==0:
    wb=w.iterator+(wt*128+kh*64)*18432
    for i in cutlass.range(64,unroll=1):
     I=i%Y
     if i>=Y:
      _hM(Z+I,(i//Y+1)%2)
     cute.arch.mbarrier_arrive_and_expect_tx(O+I,18432)
     _AD(sm+I*18432+mt*9216,wb+i*18432+mt*9216,O+I,9216)
   if N==32:
    cute.arch.griddepcontrol_wait()
    aD=tx.get_ptr().toint()
    for i in cutlass.range(64,unroll=1):
     I=i%NX
     if i>=NX:
      _hM(ag+I,(i//NX+1)%2)
     cute.arch.mbarrier_arrive_and_expect_tx(ae+I,16384)
     _j5(sm+XO+I*16384,aD,(kh*64+i)*64,mt*128,ae+I)
  else:
   cute.arch.setmaxregister_increase(232)
   F=cute.make_rmem_tensor(cute.make_layout(144),cutlass.Float32)
   F.fill(0.0)
   d0=_dl(sm)
   for hq in cutlass.range_constexpr(2):
    for j in cutlass.range(32,unroll=1):
     i=hq*32+j
     I=i%Y
     sx=i%NX
     _hM(O+I,(i//Y)%2)
     _hM(ae+sx,(i//NX)%2)
     da=d0+(XO//16)+sx*1024+g*512
     db=d0+I*1152
     cute.nvgpu.warpgroup.fence()
     for q in cutlass.range_constexpr(4):
      v=_on(da+2*q,db+2*q,tuple(F[72*hq+jj]for jj in range(72)))
      for jj in cutlass.range_constexpr(72):
       F[72*hq+jj]=v[jj]
     cute.nvgpu.warpgroup.commit_group()
     cute.nvgpu.warpgroup.wait_group(1)
     _g6(F,144)
     if N==0:
      if i>0:
       ip=i-1
       cute.arch.mbarrier_arrive(ag+ip%NX)
       if ip<64-Y:
        cute.arch.mbarrier_arrive(Z+ip%Y)
        _wB(Z+ip%Y,1-mt)
   cute.nvgpu.warpgroup.wait_group(0)
   _g6(F,144)
   pb=b+2-4*kh
   fl=flg.iterator.toint()
   aA=ws.iterator.toint()+N*16
   al=aA+(b*2+g)*PB
   Q=aA+(pb*2+g)*PB
   if kh==0:
    for c in cutlass.range_constexpr(12):
     _fU(al+c*2048,*(F[4*(6+c)+e]+F[72+4*(6+c)+e]for e in range(4)))
   else:
    for c in cutlass.range_constexpr(6):
     _fU(al+c*2048,*(F[4*c+e]for e in range(4)))
     _fU(al+(6+c)*2048,*(F[72+4*c+e]for e in range(4)))
   cute.arch.barrier(barrier_id=2+g,number_of_threads=128)
   if N==0:
    _lT(fl+(pb*2+g)*4)
    _C4(fl+(b*2+g)*4,1)
   cute.arch.barrier(barrier_id=2+g,number_of_threads=128)
   aq=128*mt+64*g+(N//32)*16+(N%32)//4
   c2=2*(N%4)
   if kh==0:
    for c in cutlass.range_constexpr(6):
     v2=_eg(Q+c*2048)
     v3=_eg(Q+(6+c)*2048)
     for e in cutlass.range_constexpr(4):
      F[4*c+e]=((F[4*c+e]+F[72+4*c+e])+v2[e])+v3[e]
    for h in cutlass.range_constexpr(2):
     pr=p.iterator.toint()+((aq+8*h)*4096+wt*128+c2)*2
     for c in cutlass.range_constexpr(6):
      _re(pr+16*c,F[4*c+2*h],F[4*c+2*h+1],True)
   else:
    for c in cutlass.range_constexpr(12):
     v=_eg(Q+c*2048)
     for e in cutlass.range_constexpr(4):
      F[4*(6+c)+e]=(v[e]+F[4*(6+c)+e])+F[72+4*(6+c)+e]
    for h in cutlass.range_constexpr(2):
     pr=p.iterator.toint()+((aq+8*h)*4096+wt*128+c2)*2
     for c in cutlass.range_constexpr(10):
      _re(pr+16*(6+c),F[4*(6+c)+2*h],F[4*(6+c)+2*h+1],True)
     _re(lg.iterator.toint()+((aq+8*h)*256+wt*8+c2)*4,F[64+2*h]+F[68+2*h],F[65+2*h]+F[69+2*h],False)
   cute.arch.barrier(barrier_id=2+g,number_of_threads=128)
   for i in cutlass.range_constexpr(2):
    if i*128+N<192:
     _AE(Q-N*16+(i*128+N)*128)
def _AY():
 _t0()
 _oE()
 _oC()
 _nE()
 _oV()
 _oU()
 _nS()
 _pC()
 _pT()
