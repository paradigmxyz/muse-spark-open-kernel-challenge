from __future__ import annotations
import ctypes
import weakref
from typing import TYPE_CHECKING,Optional,Tuple
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
from sglang.kernels.ops.gemm.hopper_bf16_lt_gemm import LtConfig,LtGemm,LtRule,LtSignature,hopper_lt_gemm_module
from sglang.kernels.ops.layernorm.muse_spark_norm_gate_jit import rms_norm_gate
import sglang.kernels.ops.moe.muse_spark_hopper_moe as _hm
from sglang.kernels.ops.moe.muse_spark_hopper_moe import(
    D_EXPERT,HIDDEN,LOCAL_EXPERTS,NUM_EXPERTS,TOP_K,counter_block_size,hopper_route,norm_weight_minus_one
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import use_symmetric_memory
from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.environ import envs
from sglang.srt.layers.attention.graph_utils import attention_input_scope,attention_query_tokens
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
from sglang.srt.layers.moe.moe_runner.triton_utils import get_config,override_config


_L0_CFG=dict(BLOCK_SIZE_M=128 ,BLOCK_SIZE_N=256 ,BLOCK_SIZE_K=64 ,GROUP_SIZE_M=8 ,num_warps=8 ,num_stages=4 )
_L0_LOG=[1 ]
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import(
    eager_on_graph,is_in_breakable_cuda_graph
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_prefill_graph_scope
from sglang.srt.runtime_context import get_forward,get_memory,get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
if TYPE_CHECKING:
  from sglang.srt.model_executor.forward_batch_info import ForwardBatch
FP8 = torch.float8_e4m3fn
QKV_SIZE = 2304
Q_SIZE=1024
BOUNDARY_RECOMPUTE_MIN_T=1024
TP_SLICE_MIN_T={ "pooler":1024 , "unpooler":1024 }
SEQ_PAR_MIN_T=2048
STOCK_SP=1
O_FULL_MIN_T = 4096
_ROUTER_MULTIPLIER=0.17677669529663687
_S201,_S197,_S184=LtSignature(201 ,1 ,0 ,2 ),LtSignature(197 ,1 ,0 ,2 ),LtSignature(184 ,1 ,0 ,2 )
_S29,_S20=LtSignature(29 ,1 ,0 ,1 ),LtSignature(20 ,1 ,0 ,1 )
_CHUNK = 16384
_NO_LIMIT=1 <<62
_LT_RULES={
    "qkv":(LtRule(_CHUNK,_NO_LIMIT,(LtConfig(66 ,184 ,1 ,0 ,0 ,0 ,35 ,0 ,2 ),)),),
    "router":(LtRule(_CHUNK,_NO_LIMIT,(LtConfig(66 ,23 ,1 ,0 ,0 ,7 ,35 ,0 ,2 ),)),),
    "o":(
        LtRule(576 ,1024 ,(_S29,)),
        LtRule(2048, 4096, (_S197, _S184, _S20, _S29)),
        LtRule(4096, _CHUNK, (_S201, _S197, _S184, _S29)),
        LtRule(_CHUNK,_NO_LIMIT,(_S201,)),
    ),
    "unpooler":(
        LtRule(576 ,1024 ,(_S29,)),
        LtRule(2048, 4096, (_S197, _S184, _S20)),
        LtRule(4096, _CHUNK, (_S201, _S197, _S184, _S29)),
        LtRule(_CHUNK,_NO_LIMIT,(_S201,)),
    ),
    "pooler":(LtRule(10240 ,_CHUNK,(_S197,_S29)),LtRule(_CHUNK,_NO_LIMIT,(_S29,))),
    "o_full":(LtRule(O_FULL_MIN_T//8 ,_CHUNK,(_S197,_S184,_S20,_S29)),),
}
def hopper_prefill_layer_supported(layer)->bool:
  attn,mlp=layer.self_attn,layer.mlp
  return(
      layer.is_moe_layer
      and(getattr(mlp.experts, "use_hopper_moe",False)or(STOCK_SP and layer.layer_idx==0 and hasattr(mlp.experts, "gate_up_proj")))
      and attn.num_heads==16
      and attn.num_kv_heads==2
      and attn.head_dim==64
      and attn.hidden_size==HIDDEN
      and attn.use_o_gate
      and attn.use_o_norm
      and attn.use_qk_norm
      and attn.norm_eps==1e-5
      and mlp.pre_expert_proj is not None
      and mlp.moe_tp_size==1
      and mlp.route_scale==1.0
      and abs(mlp.router_multiplier-_ROUTER_MULTIPLIER)<1e-9
      and mlp.pre_expert_norm.eps==1e-5
      and layer.post_attn_norm.eps==1e-8
      and not layer.post_attn_norm.has_weight
      and layer.post_feedforward_layernorm.eps==1e-8
      and layer.pre_feedforward_layernorm.eps==1e-5
      and layer.post_attention_residual_gate.use_stream_gate
      and layer.post_feedforward_residual_gate.use_stream_gate
  )
class MuseSparkHopperPrefill:
    def __init__(self,layer,next_pre_attn_norm)->None:
      self.layer=layer
      self.next_pre_attn_norm=next_pre_attn_norm
      self.ready=False
      self.seq_par=False
      self.next_fast:Optional[MuseSparkHopperPrefill]=None
      self._sliced_out=self._sliced_in=None
      self.o_bufs=self._o_in=None
      self._o_ready=False
      self._qkv_in=self._split_i=None
      self.defer_exit,self.exit_m=False,0
      self.stock=not getattr(layer.mlp.experts, "use_hopper_moe",False)
    @property
    def hop(self):

      return self.next_fast.hop if self.stock else self.layer.mlp.experts.hopper
    @torch.no_grad()
    def prepare(self)->None:
      layer=self.layer
      attn,mlp=layer.self_attn,layer.mlp
      dev=attn.qkv_proj.weight.device
      if dev.type!= "cuda":
        return
      mlp.gate._build_split2()
      def coeffs(residual):
        return residual._alpha.float().reshape(-1 ).contiguous(),residual._beta.float().reshape(-1 ).contiguous()
      self.a1,self.b1=coeffs(layer.post_attention_residual_gate)
      self.a2,self.b2=coeffs(layer.post_feedforward_residual_gate)
      eff=lambda norm,size:norm_weight_minus_one(norm._get_effective_weight(),size,dev)
      self.g_pre_ffn=eff(layer.pre_feedforward_layernorm,HIDDEN)
      self.g_post_ffn=eff(layer.post_feedforward_layernorm,HIDDEN)
      self.g_next_pre_attn=eff(self.next_pre_attn_norm,HIDDEN)
      self.g_pre_expert=eff(mlp.pre_expert_norm,D_EXPERT)
      self.g_post_expert=eff(mlp.experts.post_expert_norm,D_EXPERT)
      self.router_bias=mlp.gate.e_score_correction_bias.float().contiguous()
      self.rope=attn.rotary_emb is not None
      if self.rope:
        rope=attn.rotary_emb
        table=rope.cos_sin_cache
        if rope.is_neox_style or rope.rotary_dim!=64 or table.dtype!=torch.float32 or table.shape[-1 ]!=64 :
          return
        self.cos_sin=table.contiguous()
      else:
        self.cos_sin=torch.ones(64 ,dtype=torch.float32,device=dev)
      if attn.attn.sliding_window_size>=0 and attn.attn.sliding_window_size!=2047 :
        return
      self.local_start=torch.full((1 ,),mlp.local_expert_start,dtype=torch.int32,device=dev)
      self.rows=torch.arange(1 <<15 ,dtype=torch.int64,device=dev)
      self.gemms={}
      o_proj=attn.o_proj
      if envs.SGLANG_MUSE_SPARK_HOPPER_PREFILL_LT_GEMM.get():
        names=[ "qkv", "router", "pooler", "unpooler"]
        if o_proj.input_is_parallel and o_proj.use_dp_attention_reduce and not o_proj.use_decode_attn_tp:
          names.append( "o")
        for name in names:
          self.gemms[name]=LtGemm(_LT_RULES[name],torch.float32 if name== "router"else torch.bfloat16)
        hopper_lt_gemm_module()
      self.slice_group=None
      if mlp.tp_size>1 and envs.SGLANG_MUSE_SPARK_HOPPER_PREFILL_TP_SLICE.get():
        self.slice_group=get_parallel().tp_group
      self.seq_par=(
          self.slice_group is not None
          and envs.SGLANG_MUSE_SPARK_HOPPER_PREFILL_SEQ_PAR.get()
          and o_proj.input_is_parallel
          and o_proj.reduce_results
          and o_proj.bias is None
          and not o_proj.use_decode_attn_tp
          and get_group_rank_size(o_proj.tp_group)[1 ]==self.slice_group.world_size
      )
      self.route_rows=envs.SGLANG_MUSE_SPARK_HOPPER_PREFILL_ROUTE_ROWS.get()
      self.kv_gather=envs.SGLANG_MUSE_SPARK_HOPPER_PREFILL_KV_GATHER.get()
      if self.seq_par and envs.SGLANG_MUSE_SPARK_HOPPER_PREFILL_CE_QKV.get()and dev.index not in _CE:
        _CE[dev.index]=_CopyEngineGather.setup(self.slice_group,dev,envs.SGLANG_MUSE_SPARK_HOPPER_PREFILL_CE_QKV.get()==2 )
      self.ready=True
    def _gemm(self,name:str,x:torch.Tensor,w:torch.Tensor)->Optional[torch.Tensor]:
      gemm=self.gemms.get(name)
      return gemm(x,w)if gemm is not None and gemm.applies(x,w)else None
    def _dense(self,name:str,x:torch.Tensor,w:torch.Tensor)->torch.Tensor:
      group,T=self.slice_group,x.shape[0 ]
      if group is not None and T>=TP_SLICE_MIN_T[name]and T%group.world_size==0 :
        m=T//group.world_size
        x=x[group.rank_in_group*m:][:m]
      y=self._gemm(name,x,w)
      y=bf16_gemm_dispatch(x,w,None)if y is None else y
      if x.shape[0 ]==T:
        return y
      out=torch.empty((T,w.shape[0 ]),dtype=y.dtype,device=y.device)
      group.all_gather_into_tensor(out,y)
      return out
    def _o_projection(self,og:torch.Tensor)->torch.Tensor:
        o_proj=self.layer.self_attn.o_proj
        gemm=self.gemms.get( "o")
        if gemm is None or o_proj.bias is not None or not gemm.applies(og,o_proj.weight):
          return o_proj(og)[0 ]
        _,tp_size=get_group_rank_size(o_proj.tp_group)
        with use_symmetric_memory(get_parallel().attn_tp_group):
          a=gemm(og,o_proj.weight)
        if o_proj.reduce_results and tp_size>1 and not should_skip_mlp_all_reduce():
          a=get_parallel().attn_tp_group.all_reduce(a)
        return a
    def applies(self,attn_input:torch.Tensor,forward_batch:ForwardBatch)->bool:
      if not(self.ready and forward_batch.forward_mode==ForwardMode.EXTEND):
        return False
      if not(is_in_breakable_cuda_graph()and is_in_prefill_graph_scope()):
        return False
      hopper=self.hop if not self.stock or self.next_fast else None
      if hopper is None or attn_input.shape[0 ]==0 or attn_input.shape[0 ]>self.rows.numel():
        return False
      if get_forward().sp_active or is_cp_active(forward_batch)or self.stock and not self._seq_par(attn_input.shape[0 ]):
        return False
      if get_memory().enable_unified_memory or forward_batch.dcp_kv_mask is not None:
        return False
      if forward_batch.encoder_lens is not None:
        return False
      backend=get_attn_backend()
      attn=self.layer.self_attn.attn
      return(
          type(backend).__name__== "FlashAttentionBackend"
          and backend.fa_impl_ver==3
          and backend.page_size==1
          and backend.kv_cache_dtype == FP8
          and not backend.use_mla
          and not backend.fa_skip_kv_cache
          and attn.k_scale is None
          and attn.v_scale is None
      )
    def forward(
        self,positions:torch.Tensor,stream:torch.Tensor,attn_input:torch.Tensor,forward_batch:ForwardBatch
    )->Tuple[torch.Tensor,torch.Tensor]:
      attn=self.layer.self_attn
      T=attn_input.shape[0 ]
      ref,self._o_in=self._o_in,None
      self._o_ready=ref is not None and ref()is attn_input
      qref,self._qkv_in=self._qkv_in,None
      qkv=qref[1 ]if qref is not None and qref[0 ]()is attn_input else self._qkv(attn_input)
      q8=attn_input.new_empty((T,Q_SIZE),dtype=torch.uint8)
      og=attn_input.new_empty((T,Q_SIZE),dtype=torch.bfloat16)
      _eager_attention(self,qkv,q8,og)
      return self._post_attention(stream,qkv,og,forward_batch)
    def _qkv(self,x:torch.Tensor)->torch.Tensor:
      attn=self.layer.self_attn
      y=None if attn.qkv_proj.bias is not None else self._gemm( "qkv",x,attn.qkv_proj.weight)
      return attn.qkv_proj(x)[0 ]if y is None else y
    def _post_attention(
        self,stream:torch.Tensor,qkv:torch.Tensor,og:torch.Tensor,forward_batch:ForwardBatch
    )->Tuple[torch.Tensor,torch.Tensor]:
      layer=self.layer
      mlp=layer.mlp
      hopper=self.hop
      mod=hopper.module
      T=og.shape[0 ]
      dev=og.device
      sliced=self._take_sliced_in(stream)
      if self._seq_par(T):
        return self._seq_par_post_attention(stream,og,forward_batch)
      if sliced:
        raise RuntimeError( "a row-sliced residual stream reached a step that is not sequence-parallel")
      a=self._o_projection(og)
      h=torch.empty((T,HIDDEN),dtype=torch.bfloat16,device=dev)
      zb=torch.empty((counter_block_size(T),),dtype=torch.int32,device=dev)
      recompute=T>=BOUNDARY_RECOMPUTE_MIN_T
      if recompute:
        r1=torch.empty((T,),dtype=torch.float32,device=dev)
        mod.boundary_rc(a,stream,self.a1,self.b1,self.g_pre_ffn,stream,h,1 ,zb,a,r1,self.a1,self.b1)
        stream1=None
      else:
        stream1=torch.empty((T,HIDDEN),dtype=torch.float32,device=dev)
        mod.boundary(a,stream,self.a1,self.a1,self.b1,self.g_pre_ffn,stream1,h,False,zb)
      main=torch.cuda.current_stream()
      side=mlp._side_stream()
      side.wait_stream(main)
      with torch.cuda.stream(side):
        logits=self._gemm( "router",h,mlp.gate._split2_hilo)
        if logits is None:
          logits=torch.mm(h,mlp.gate._split2_hilo.t(),out_dtype=torch.float32)
        num_real=forward_batch.num_token_non_padded
        if num_real is None:
          num_real=torch.full((1 ,),T,dtype=torch.int32,device=dev)
        ids,topw,lid,pos=hopper_route(
            mod,logits,self.router_bias,self.local_start,zb[:LOCAL_EXPERTS],num_real.to(torch.int32)
        )
      p=self._dense( "pooler",h,mlp.pre_expert_proj.weight)
      main.wait_stream(side)
      if(capturer:=get_global_experts_capturer())is not None:
        capturer.capture(layer_id=mlp.layer_idx,topk_indices=ids)
      moe=hopper.experts_from_routes(
          p,self.g_pre_expert,self.g_post_expert,lid,pos,zb[:LOCAL_EXPERTS],zb[LOCAL_EXPERTS:],topw
      )
      if mlp.tp_size>1 :
        moe=tensor_model_parallel_all_reduce(moe)
      f=self._dense( "unpooler",moe,mlp.post_expert_proj.weight)
      stream2=torch.empty((T,HIDDEN),dtype=torch.float32,device=dev)
      hidden=torch.empty((T,HIDDEN),dtype=torch.bfloat16,device=dev)
      if recompute:
        mod.boundary_rc(
            f,stream,self.a2,self.b2,self.g_next_pre_attn,stream2,hidden,2 ,self.g_post_ffn,a,r1,
            self.a1,self.b1,
        )
      else:
        mod.boundary(
            f,stream1,self.g_post_ffn,self.a2,self.b2,self.g_next_pre_attn,stream2,hidden,True,zb[:0 ]
        )
      return stream2,hidden
    def _seq_par(self,T:int)->bool:
      return(
          self.seq_par
          and T>=SEQ_PAR_MIN_T
          and self._stock_reduces_by_nccl(T)
          and all(T>=t for t in TP_SLICE_MIN_T.values())
          and T%self.slice_group.world_size==0
          and not should_skip_mlp_all_reduce()
      )
    def _stock_reduces_by_nccl(self,T:int)->bool:
      ca=self.slice_group.ca_comm
      return ca is None or ca.disabled or not any(
          ca.should_custom_ar(torch.empty((T,n),dtype=torch.bfloat16,device= "meta"))for n in(HIDDEN,D_EXPERT)
      )
    def _take_sliced_in(self,stream:torch.Tensor)->bool:
      ref,self._sliced_in=self._sliced_in,None
      return ref is not None and ref()is stream
    def check_full_stream(self,stream:torch.Tensor)->None:
      if self._take_sliced_in(stream):
        raise RuntimeError( "a row-sliced residual stream reached the stock layer")
    def stream_for_capture(self,stream:torch.Tensor,dtype:torch.dtype)->torch.Tensor:
      ref=self._sliced_out
      if ref is None or ref()is not stream:
        return stream.to(dtype)
      m=stream.shape[0 ]//self.slice_group.world_size
      out=torch.empty(stream.shape,dtype=dtype,device=stream.device)
      return self._all_gather(out,{r:stream[r*m:][:m].to(dtype)for r in self._ranks()})
    def _ranks(self)->Tuple[int,...]:
      return(self.slice_group.rank_in_group,)
    def _reduce_scatter(self,name:str,x:torch.Tensor)->torch.Tensor:
      group=self.slice_group
      out=torch.empty((x.shape[0 ]//group.world_size,x.shape[1 ]),dtype=x.dtype,device=x.device)
      group.reduce_scatter_tensor(out,x)
      return out
    def _all_gather(self,out:torch.Tensor,parts:dict)->torch.Tensor:
      group=self.slice_group
      group.all_gather_into_tensor(out,parts[group.rank_in_group])
      return out
    def _dense_rows(self,name:str,x:torch.Tensor,w:torch.Tensor)->torch.Tensor:
      y=self._gemm(name,x,w)
      return bf16_gemm_dispatch(x,w,None)if y is None else y
    def _route_rows(self,mod,logits:torch.Tensor,n:torch.Tensor)->torch.Tensor:
      cnt=torch.empty((LOCAL_EXPERTS,),dtype=torch.int32,device=logits.device)
      ids,w,_,_=hopper_route(mod,logits,self.router_bias,self.local_start,cnt,n)
      return torch.cat((ids,w.view(torch.int32)),1 )
    def _o_full(self,T:int)->bool:
      if self.o_bufs is None or T<O_FULL_MIN_T:
        return False
      return self.gemms[ "o_full"].plan(T//self.slice_group.world_size,HIDDEN,HIDDEN)is not None
    def _o_exchange(self,og:torch.Tensor)->torch.Tensor:
      recv=torch.empty_like(og)
      self.slice_group.all_to_all_single(recv.view(-1 ),og.view(-1 ))
      return recv
    def _o_from_exchange(self,recv:torch.Tensor)->torch.Tensor:
      ws=self.slice_group.world_size
      m=recv.shape[0 ]//ws
      x=torch.empty((m,ws*Q_SIZE),dtype=recv.dtype,device=recv.device)
      _copy8(x.view(m,ws,Q_SIZE),recv.view(ws,m,Q_SIZE).transpose(0 ,1 ))
      return self.gemms[ "o_full"](x,self.o_bufs[1 ])
    def _prefetch_next_o(self,hidden:torch.Tensor)->None:
      nxt=self.next_fast
      self.slice_group.all_gather_into_tensor(self.o_bufs[0 ],nxt.layer.self_attn.o_proj.weight)
      nxt._o_in=weakref.ref(hidden)
    def _o_weight_layout(self)->None:
      ws=self.slice_group.world_size
      g,w=self.o_bufs
      _copy8(w.view(HIDDEN,ws,Q_SIZE),g.view(ws,HIDDEN,Q_SIZE).transpose(0 ,1 ))
    def _o_partial(self,og:torch.Tensor)->torch.Tensor:
      o_proj=self.layer.self_attn.o_proj
      gemm=self.gemms.get( "o")
      if gemm is not None and gemm.applies(og,o_proj.weight):
        return gemm(og,o_proj.weight)
      return o_proj(og,skip_all_reduce=True)[0 ]
    def _seq_par_post_attention(
        self,stream:torch.Tensor,og:torch.Tensor,forward_batch:ForwardBatch
    )->Tuple[torch.Tensor,torch.Tensor]:
      layer=self.layer
      mlp=layer.mlp
      hopper=self.hop
      mod=hopper.module
      T=og.shape[0 ]
      dev=og.device
      m=T//self.slice_group.world_size
      ranks=self._ranks()
      def rows(t,r):
        return t if t.shape[0 ]==m else t[r*m:][:m]
      if self._o_ready and self._o_full(T):
        o2=_O2.get(dev.index)
        a=(self.gemms[ "o_full"](o2.push(og,mlp.layer_idx%2 ),self.o_bufs[1 ])if o2 and T//o2.ws<=o2.m
             else self._o_from_exchange(self._o_exchange(og)))
      else:
        a=self._reduce_scatter( "o",self._o_partial(og))
      zb=torch.empty((counter_block_size(T),),dtype=torch.int32,device=dev)
      per={}
      for r in ranks:
        a_r,s_r=rows(a,r),stream[r*m:][:m]
        h_r=torch.empty((m,HIDDEN),dtype=torch.bfloat16,device=dev)
        r1_r=torch.empty((m,),dtype=torch.float32,device=dev)
        mod.boundary_rc(a_r,s_r,self.a1,self.b1,self.g_pre_ffn,s_r,h_r,1 ,zb,a_r,r1_r,self.a1,self.b1)
        per[r]=(a_r,s_r,h_r,r1_r)
      main=torch.cuda.current_stream()
      side=mlp._side_stream()
      num_real=forward_batch.num_token_non_padded
      if num_real is None:
        num_real=torch.full((1 ,),T,dtype=torch.int32,device=dev)
      num_real=num_real.to(torch.int32)
      sp=_SPLIT.get(dev.index)if self._split_i is not None and T>=SPLIT_MIN_T else None
      side.wait_stream(main)
      hilo=mlp.gate._split2_hilo
      with torch.cuda.stream(side):
        logit_parts={}
        for r in ranks:
          lg=self._gemm( "router",per[r][2 ],hilo)
          logit_parts[r]=torch.mm(per[r][2 ],hilo.t(),out_dtype=torch.float32)if lg is None else lg
          if self.route_rows:
            logit_parts[r]=self._route_rows(mod,logit_parts[r],(num_real-r*m).clamp(0 ,m))

        width,dtype=(2 *TOP_K,torch.int32)if self.route_rows else(hilo.shape[0 ],torch.float32)
        gathered=self._all_gather(torch.empty((T,width),dtype=dtype,device=dev),logit_parts)
        g_ev=torch.cuda.Event()
        g_ev.record()
      p_parts={r:self._dense_rows( "pooler",per[r][2 ],mlp.pre_expert_proj.weight)for r in ranks}
      main.wait_event(g_ev)
      with torch.cuda.stream(side):
        if self.route_rows:
          ids,topw=gathered[:,:TOP_K].contiguous(),gathered[:,TOP_K:].contiguous().view(torch.float32)
          lid,pos=torch.empty_like(ids),torch.empty_like(ids)
          rid,extra=(ids,None)if sp is None else sp.routes(mod,ids,topw,num_real,T,self.rows)
          mod.moe_ids_to_routes(rid,self.local_start,lid,pos,zb[:LOCAL_EXPERTS],num_real,hilo.shape[0 ]//2 )
        else:
          ids,topw,lid,pos=hopper_route(
              mod,gathered,self.router_bias,self.local_start,zb[:LOCAL_EXPERTS],num_real
          )
      p=self._all_gather(torch.empty((T,D_EXPERT),dtype=torch.bfloat16,device=dev),p_parts)
      main.wait_stream(side)
      if sp is not None:
        side.wait_stream(main)
        with torch.cuda.stream(side):
          sp.pull(self._split_i,extra[0 ])
          s_ev=torch.cuda.Event()
          s_ev.record()
      hidden=torch.empty((T,HIDDEN),dtype=torch.bfloat16,device=dev)
      nxt=self.next_fast
      keep_sliced=nxt is not None and nxt.applies(hidden,forward_batch)and nxt._seq_par(T)
      w_ev=ow=None
      if keep_sliced and nxt._o_full(T)and getattr(self, "_ow",None):
        ow,nxt._o_in=self._ow[0 ].gather(self._ow[1 ],self.o_bufs[1 ]),weakref.ref(hidden)
      elif keep_sliced and nxt._o_full(T):
        side.wait_stream(main)
        with torch.cuda.stream(side):
          self._prefetch_next_o(hidden)
          w_ev=torch.cuda.Event()
          w_ev.record()
      if(capturer:=get_global_experts_capturer())is not None:
        capturer.capture(layer_id=mlp.layer_idx,topk_indices=ids)
      rb=_RB.get(dev.index)if self.route_rows and not self.stock and _hm.MOE_LARGE_T<=T<=RB_T else None
      if self.stock:
        with override_config(_L0_CFG if p.shape[0] >= 8192 else None):
          if _L0_LOG and get_config():
            print( "[muse-comm] l0cfg=1 rank %d T %d %s\n"%(torch.cuda.current_device(),p.shape[0 ],get_config()),end= "",flush=True)
            _L0_LOG.clear()
          moe=mlp.experts(mlp.pre_expert_norm(p),topw,ids,mlp.experts.post_expert_norm)
      elif rb:
        moe=hopper.experts_rb(p,self.g_pre_expert,lid,pos,zb[:LOCAL_EXPERTS],zb[LOCAL_EXPERTS:],rb.ib,m)
      else:
        moe=hopper.experts_from_routes(
            p,self.g_pre_expert,self.g_post_expert,lid,pos,zb[:LOCAL_EXPERTS],zb[LOCAL_EXPERTS:],topw
        )
      if sp is not None:
        main.wait_event(s_ev)
        sp.borrowed(hopper,self._split_i,p,moe,extra,self.g_pre_expert,self.g_post_expert,rb)
      if w_ev is not None:
        main.wait_event(w_ev)
        side.wait_stream(main)
        with torch.cuda.stream(side):
          self._o_weight_layout()
      moe=rb.combine(ids,rid,extra[0 ]if sp else rb.noplan,topw,self.g_post_expert,num_real,m)if rb else self._reduce_scatter(
          "experts",moe)

      defer=nxt is None and self.defer_exit and not keep_sliced
      stream2=torch.empty((T,HIDDEN),dtype=torch.float32,device=dev)
      hidden_parts,stream_parts={},{}
      for r in ranks:
        a_r,s_r,_,r1_r=per[r]
        f_r=self._dense_rows( "unpooler",rows(moe,r),mlp.post_expert_proj.weight)
        s2_r=stream2[r*m:][:m]if keep_sliced or defer else torch.empty((m,HIDDEN),dtype=torch.float32,device=dev)
        hidden_parts[r]=torch.empty((m,HIDDEN),dtype=torch.bfloat16,device=dev)
        mod.boundary_rc(
            f_r,s_r,self.a2,self.b2,self.g_next_pre_attn,s2_r,hidden_parts[r],2 ,self.g_post_ffn,a_r,
            r1_r,self.a1,self.b1,
        )
        stream_parts[r]=s2_r
      ce=_CE.get(dev.index)if nxt is not None and nxt.applies(hidden,forward_batch)else None
      part=hidden_parts.get(self.slice_group.rank_in_group)if ce is not None else None
      if part is not None and part.numel()*part.element_size()<=ce.nbytes:
        q=ce.gather(hidden,part,nxt._qkv,mlp.layer_idx%2 )
        nxt._qkv_in=(weakref.ref(hidden),q)
      else:
        self._all_gather(hidden,hidden_parts)
      if keep_sliced:
        self._sliced_out=nxt._sliced_in=weakref.ref(stream2)
      else:
        self._sliced_out=None
        if defer:
          self.exit_m=m
        else:
          self._all_gather(stream2,stream_parts)
      if w_ev is not None:
        main.wait_stream(side)
      if ow is not None:
        main.wait_stream(ow)
      return stream2,hidden
_CE={}
_CE_LOG=[]
_ARM={}
class _OWeightCE:
  def __init__(self,group,dev,shards):
    import cuda.bindings.driver as cu
    self.cu,self.ws,self.rank,self.shards=cu,group.world_size,group.rank_in_group,shards
    self.copy=torch.cuda.Stream(dev)
    self.mine=[]
    for w in shards:
      err,base,_=cu.cuMemGetAddressRange(cu.CUdeviceptr(w.data_ptr()))
      err2,h=cu.cuIpcGetMemHandle(base)if not err else(err,None)
      if err or err2:
        raise RuntimeError( "IPC weight handle: %s %s"%(err,err2))
      self.mine.append((ctypes.string_at(h.getPtr(),64 ),w.data_ptr()-int(base)))
  def open(self,allh):
    cu,opened,self.src=self.cu,{},[]
    for r,hs in enumerate(allh):
      row=[]
      for i,(hb,off)in enumerate(hs):
        if r!=self.rank and(r,hb)not in opened:
          h=cu.CUipcMemHandle()
          ctypes.memmove(h.getPtr(),hb,64 )
          err,p=cu.cuIpcOpenMemHandle(h,cu.CUipcMem_flags.CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
          if err:
            raise RuntimeError( "IPC open %d: %s"%(r,err))
          opened[(r,hb)]=int(p)
        row.append(self.shards[i].data_ptr()if r==self.rank else opened[(r,hb)]+off)
      self.src.append(row)
  def gather(self,i,w):
    cu,k,cs=self.cu,w.shape[1 ]//self.ws*w.element_size(),self.copy
    cs.wait_stream(torch.cuda.current_stream())
    for j in range(self.ws):
      r=(self.rank+j)%self.ws
      c=cu.CUDA_MEMCPY2D()
      c.srcMemoryType=c.dstMemoryType=cu.CUmemorytype.CU_MEMORYTYPE_DEVICE
      c.srcDevice,c.srcPitch,c.WidthInBytes,c.Height=cu.CUdeviceptr(self.src[r][i]),k,k,w.shape[0 ]
      c.dstDevice,c.dstPitch=cu.CUdeviceptr(w.data_ptr()+r*k),w.stride(0 )*w.element_size()
      err=cu.cuMemcpy2DAsync(c,cu.CUstream(cs.cuda_stream))[0 ]
      if err:
        raise RuntimeError( "copy-engine 2D copy: %s"%err)
    return cs
  @classmethod
  def setup(cls,group,dev,shards,w):
    res,ws,allh={},group.world_size,[None]*group.world_size
    def step(f):
      try:
        return 1 if f()is not False else 0
      except Exception as e:
        res.setdefault( "msg",repr(e)[:160 ])
        return 0
    def build():
      res[ "ow"]=cls(group,dev,shards)
    def check(i,run):
      parts=[torch.empty((shards[i].numel()//2 ,),dtype=torch.int32)for _ in range(ws)]
      torch.distributed.all_gather(parts,shards[i].view(torch.int32).reshape(-1 ).cpu(),group=group.cpu_group)
      w.zero_()
      run()
      torch.cuda.synchronize()
      ref=torch.cat([p.view(torch.int16).view(shards[i].shape)for p in parts],1 )
      return torch.equal(w.view(torch.int16).cpu(),ref)
    ok=step(build)
    step(lambda:torch.distributed.all_gather_object(allh,res[ "ow"].mine if ok else None,group=group.cpu_group))
    ok=_min_over_ranks(group,ok and None not in allh and step(lambda:res[ "ow"].open(allh)))
    if ok:
      ow,cur,graph=res[ "ow"],torch.cuda.current_stream(),torch.cuda.CUDAGraph()
      def eager(i):
        return lambda:cur.wait_stream(ow.gather(i,w))
      def capture():
        with torch.cuda.graph(graph):
          torch.cuda.current_stream().wait_stream(ow.gather(0 ,w))
      for f in(lambda:check(0 ,eager(0 )),lambda:check(len(shards)-1 ,eager(len(shards)-1 )),capture,
                lambda:check(0 ,graph.replay)):
        ok=ok and _min_over_ranks(group,step(f))
      del graph
    _ARM[ "owce"]=int(bool(ok))
    _CE_LOG.append( "[muse-comm] owce=%d rank %d %s"%(ok,group.rank_in_group,res.get( "msg", "")))
    return res[ "ow"]if ok else None
_O2={}
class _OCE:
  def __init__(self,group,dev):
    import cuda.bindings.driver as cu
    self.cu,self.group,self.ws,self.rank=cu,group,group.world_size,group.rank_in_group
    self.m=_CHUNK//self.ws
    self.x=torch.empty((2 ,self.m,HIDDEN),dtype=torch.bfloat16,device=dev)
    err,base,_=cu.cuMemGetAddressRange(cu.CUdeviceptr(self.x.data_ptr()))
    err2,h=cu.cuIpcGetMemHandle(base)if not err else(err,None)
    if err or err2:
      raise RuntimeError( "IPC o2ce: %s %s"%(err,err2))
    self.handle=(ctypes.string_at(h.getPtr(),64 ),self.x.data_ptr()-int(base))
    self.tick=torch.zeros((8 ,),dtype=torch.float32,device=dev)
    self.copy=torch.cuda.Stream(dev)
  def open(self,hs):
    cu,self.ptrs=self.cu,[]
    for r,(hb,off)in enumerate(hs):
      if r==self.rank:
        self.ptrs.append(self.x.data_ptr())
        continue
      h=cu.CUipcMemHandle()
      ctypes.memmove(h.getPtr(),hb,64 )
      err,p=cu.cuIpcOpenMemHandle(h,cu.CUipcMem_flags.CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
      if err:
        raise RuntimeError( "IPC open %d: %s"%(r,err))
      self.ptrs.append(int(p)+off)
  def push(self,og,slot):
    cu,ws,r,main=self.cu,self.ws,self.rank,torch.cuda.current_stream()
    m,q,bad=og.shape[0 ]//ws,og.shape[1 ]*og.element_size(),0
    x,cs,off=self.x[slot,:m],cu.CUstream(self.copy.cuda_stream),slot*self.x[0 ].numel()*2 +r*q
    self.copy.wait_stream(main)
    for i in range(1 ,ws):
      p=(r+i)%ws
      c=cu.CUDA_MEMCPY2D()
      c.srcMemoryType=c.dstMemoryType=cu.CUmemorytype.CU_MEMORYTYPE_DEVICE
      c.srcDevice,c.srcPitch,c.WidthInBytes,c.Height=cu.CUdeviceptr(og.data_ptr()+p*m*q),q,q,m
      c.dstDevice,c.dstPitch=cu.CUdeviceptr(self.ptrs[p]+off),ws*q
      bad=bad or cu.cuMemcpy2DAsync(c,cs)[0 ]
    x.view(m,ws,-1 )[:,r].copy_(og[r*m:][:m])
    main.wait_stream(self.copy)
    with self.group.pynccl_comm.change_state(enable=True):
      self.group.pynccl_comm.all_reduce(self.tick)
    if bad:
      raise RuntimeError( "o2ce copy: %s"%bad)
    return x
  @classmethod
  def setup(cls,group,dev):
    ws,r,res=group.world_size,group.rank_in_group,{ "h":[None]*group.world_size}
    def step(f):
      try:
        f()
        return 1
      except Exception as e:
        res.setdefault( "msg",repr(e)[:160 ])
        return 0
    def build():
      res[ "o"]=cls(group,dev)
    step(build)
    ok=step(lambda:torch.distributed.all_gather_object(res[ "h"],getattr(res.get( "o"), "handle",None),group=group.cpu_group))
    ok=_min_over_ranks(group,ok and None not in res[ "h"]and step(lambda:res[ "o"].open(res[ "h"])))
    if ok:
      o,m=res[ "o"],64
      og=(torch.arange(m*HIDDEN//2 ,dtype=torch.int32)*7919 +1009 *r).view(ws*m,-1 )
      parts=[torch.empty_like(og)for _ in range(ws)]
      ok=_min_over_ranks(group,step(lambda:torch.distributed.all_gather(parts,og,group=group.cpu_group)))
      ref=torch.cat([q.view(torch.int16)[r*m:][:m]for q in parts],1 )
      og=og.view(torch.int16).to(dev).view(torch.bfloat16)
      graph=torch.cuda.CUDAGraph()
      def capture():
        with torch.cuda.graph(graph):
          o.push(og,1 )
      for f in(lambda:o.push(og,0 ),capture,graph.replay,torch.cuda.synchronize):
        ok=ok and _min_over_ranks(group,step(f))
      ok=_min_over_ranks(group,ok and all(torch.equal(o.x[s,:m].view(torch.int16).cpu(),ref)for s in(0 ,1 )))
      del graph,og
      torch.cuda.empty_cache()
    _ARM[ "o2ce"]=int(bool(ok))
    _CE_LOG.append( "[muse-comm] o2ce=%d rank %d %s"%(ok,r,res.get( "msg", "")))
    return res[ "o"]if ok else None
class _CopyEngineGather:
  nbytes=32 <<20
  def __init__(self,group,dev,after_all):
    import cuda.bindings.driver as cu
    self.cu,self.group,self.ws,self.rank,self.after_all=cu,group,group.world_size,group.rank_in_group,after_all
    err,self.base=cu.cuMemAlloc(2 *self.nbytes)
    err2,h=cu.cuIpcGetMemHandle(self.base)if not err else(err,None)
    if err or err2:
      raise RuntimeError( "IPC staging: %s %s"%(err,err2))
    self.handle=ctypes.string_at(h.getPtr(),64 )
    self.ev=[torch.cuda.Event()for _ in range(self.ws)]
    self.tick=torch.zeros((8 ,),dtype=torch.float32,device=dev)
    self.copy=torch.cuda.Stream(dev)
  def open(self,handles):
    cu,self.ptrs=self.cu,[]
    for r,hb in enumerate(handles):
      if r==self.rank:
        self.ptrs.append(int(self.base))
        continue
      h=cu.CUipcMemHandle()
      ctypes.memmove(h.getPtr(),hb,64 )
      err,p=cu.cuIpcOpenMemHandle(h,cu.CUipcMem_flags.CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
      if err:
        raise RuntimeError( "IPC open %d: %s"%(r,err))
      self.ptrs.append(int(p))
  def gather(self,out,part,fn=None,slot=0 ):
    cu,n,m,main=self.cu,part.numel()*part.element_size(),part.shape[0 ],torch.cuda.current_stream()
    cs,ms,off=cu.CUstream(self.copy.cuda_stream),cu.CUstream(main.cuda_stream),slot*self.nbytes
    bad=cu.cuMemcpyDtoDAsync(self.ptrs[self.rank]+off,part.data_ptr(),n,ms)[0 ]
    with self.group.pynccl_comm.change_state(enable=True):
      self.group.pynccl_comm.all_reduce(self.tick)
    self.copy.wait_stream(main)
    order=[(self.rank+i)%self.ws for i in range(self.ws)]
    for p in order[1 :]:
      bad=bad or cu.cuMemcpyDtoDAsync(out.data_ptr()+p*n,self.ptrs[p]+off,n,cs)[0 ]
      self.ev[p].record(self.copy)
    out[self.rank*m:][:m].copy_(part)
    if bad or fn is None or self.after_all:
      main.wait_stream(self.copy)
    if bad:
      raise RuntimeError( "copy-engine copy: %s"%bad)
    ys={}
    for p in order if fn is not None else():
      if p!=self.rank and not self.after_all:
        main.wait_event(self.ev[p])
      ys[p]=fn(out[p*m:][:m])
    main.wait_stream(self.copy)
    return torch.cat([ys[p]for p in range(self.ws)])if fn is not None else out
  @classmethod
  def setup(cls,group,dev,after_all):
    bf,ws,res=torch.bfloat16,group.world_size,{ "h":[None]*group.world_size}
    def step(f):
      try:
        f()
        return 1
      except Exception as e:
        res.setdefault( "msg",repr(e)[:160 ])
        return 0
    def build():
      res[ "ce"]=cls(group,dev,after_all)
    step(build)
    ok=step(lambda:torch.distributed.all_gather_object(res[ "h"],getattr(res.get( "ce"), "handle",None),group=group.cpu_group))
    ok=_min_over_ranks(group,ok and None not in res[ "h"]and step(lambda:res[ "ce"].open(res[ "h"])))
    if ok:
      ce,part=res[ "ce"],torch.full((256 ,HIDDEN),group.rank_in_group+0.5 ,dtype=bf,device=dev)
      a,c=(torch.empty((ws*256 ,HIDDEN),dtype=bf,device=dev)for _ in range(2 ))
      b=torch.cat([torch.full((256 ,HIDDEN),r+0.5 ,dtype=bf,device=dev)for r in range(ws)])
      graph=torch.cuda.CUDAGraph()
      def capture():
        with torch.cuda.graph(graph):
          res[ "y"]=ce.gather(c,part,lambda x:x*2 ,slot=1 )
      for f in(lambda:res.update(e=ce.gather(a,part,lambda x:x*2 ,slot=0 )),capture,graph.replay,torch.cuda.synchronize):
        ok=ok and _min_over_ranks(group,step(f))
      ok=_min_over_ranks(group,ok and torch.equal(a,b)and torch.equal(c,b)and all(torch.equal(res[k],b*2 )for k in "ey"))
      res.pop( "y",None),res.pop( "e",None)
      del graph,part,a,b,c
      torch.cuda.empty_cache()
    _ARM[ "ipc_qkv"]=int(bool(ok))
    _CE_LOG.append( "[muse-comm] ipc_qkv=%d rank %d ev %s"%(ok,group.rank_in_group,res.get( "msg", "")))
    return res[ "ce"]if ok else None
SPLIT_MIN_T=1 <<12
_SPLIT={}
_ARMED=[ "split=0: no set-up call"]
@triton.jit
def _split_plan_kernel(cnt_ptr, plan_ptr, J: tl.constexpr, NB: tl.constexpr, QB: tl.constexpr, MINQ: tl.constexpr,
                       FIX: tl.constexpr, CAP: tl.constexpr, MOVE: tl.constexpr):
    e = tl.arange(0, 256)
    r8 = tl.arange(0, 8)
    c = tl.load(cnt_ptr + e)
    own = e // 32
    load = tl.zeros([8], dtype=tl.int32)
    for r in tl.static_range(8):
        load = tl.where(r8 == r, tl.sum(tl.where(own == r, c, 0), 0), load)
    mean = tl.sum(c, 0) // 8
    used = tl.zeros([8], dtype=tl.int32)
    took = tl.zeros([8], dtype=tl.int32)
    sent = tl.zeros([8], dtype=tl.int32)
    done = tl.zeros([256], dtype=tl.int32)
    go = mean >= 0
    for j in tl.static_range(J):
        h = tl.argmax(load, 0)
        cand = tl.where((own == h) & (done == 0), c, -1)
        em = tl.argmax(cand, 0)
        ce = tl.max(cand, 0)
        eff = tl.where((used < NB) & (r8 != h), load + tl.where(used == 0, FIX, 0), 1 << 30)
        b = tl.argmin(eff, 0)
        isb, ish = r8 == b, r8 == h
        q = tl.minimum(tl.minimum(tl.max(load, 0) - mean, mean + 1024 - tl.min(eff, 0)), (tl.max(load, 0) - tl.min(eff, 0)) >> 1)
        q = tl.minimum(q, tl.minimum(256 * ((ce >> 8) - 1), QB - tl.sum(tl.where(isb, took, 0), 0)))
        q = (q >> 8) << 8
        go = go & (q >= MINQ) & (tl.sum(tl.where(ish, sent, 0), 0) < CAP)
        tl.store(plan_ptr + 4 * j, tl.where(go, em, -1))
        tl.store(plan_ptr + 4 * j + 1, tl.where(go, b, -1))
        tl.store(plan_ptr + 4 * j + 2, tl.sum(tl.where(isb, used, 0), 0))
        tl.store(plan_ptr + 4 * j + 3, ce - q * MOVE)
        q = tl.where(go, q, 0)
        load = load - tl.where(ish, q, 0) + tl.where(isb & go, q + tl.where(used == 0, FIX, 0), 0)
        took += tl.where(isb, q, 0)
        used += tl.where(isb & go, 1, 0)
        sent += tl.where(ish & go, 1, 0)
        done = tl.where((e == em) & go, 1, done)
@triton.jit
def _split_pull_kernel(tab_ptr, plan_ptr, me, d13_ptr, d2_ptr, gtab_ptr, g13_ptr, g2_ptr, N13: tl.constexpr,
                       N2: tl.constexpr, P: tl.constexpr, BLK: tl.constexpr):
    j = tl.program_id(0)
    part = tl.program_id(1)
    e = tl.load(plan_ptr + 4 * j)
    if (e >= 0) & (tl.load(plan_ptr + 4 * j + 1) == me):
        s = tl.load(plan_ptr + 4 * j + 2).to(tl.int64)
        le = (e % 32).to(tl.int64)
        offs = tl.arange(0, BLK)
        a = tl.load(tab_ptr + 2 * (e // 32)).to(tl.pointer_type(tl.int64)) + le * N13
        for k in range(part * BLK, N13, P * BLK):
            tl.store(d13_ptr + s * N13 + k + offs, tl.load(a + k + offs))
        a = tl.load(tab_ptr + 2 * (e // 32) + 1).to(tl.pointer_type(tl.int64)) + le * N2
        for k in range(part * BLK, N2, P * BLK):
            tl.store(d2_ptr + s * N2 + k + offs, tl.load(a + k + offs))
        if part == 0:
            tl.store(g13_ptr + s, tl.load(gtab_ptr + e))
            tl.store(g2_ptr + s, tl.load(gtab_ptr + 256 + e))
@triton.jit
def _split_rows_kernel(p_ptr, tokl_ptr, n_ptr, x_ptr, H: tl.constexpr):
    i = tl.program_id(0)
    if i < tl.load(n_ptr):
        offs = tl.arange(0, H)
        tl.store(x_ptr + i.to(tl.int64) * H + offs, tl.load(p_ptr + tl.load(tokl_ptr + i) * H + offs))
@triton.jit
def _split_add_kernel(y_ptr, rrow_ptr, lid_ptr, w_ptr, pw_ptr, tokl_ptr, n_ptr, moe_ptr, H: tl.constexpr):
    i = tl.program_id(0)
    if i < tl.load(n_ptr):
        offs = tl.arange(0, H)
        pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
        acc = tl.zeros([H], dtype=tl.float32)
        for k in tl.static_range(8):
            if tl.load(lid_ptr + i * 8 + k) >= 0:
                yk = tl.load(y_ptr + tl.load(rrow_ptr + i * 8 + k).to(tl.int64) * H + offs).to(tl.float32) * pw
                acc += (yk * tl.rsqrt(tl.sum(yk * yk, 0) / H + 1e-8)) * tl.load(w_ptr + i * 8 + k)
        dst = moe_ptr + tl.load(tokl_ptr + i) * H + offs
        tl.store(dst, (tl.load(dst).to(tl.float32) + acc).to(tl.bfloat16))
def _ck(t):
  v=t.reshape(-1 ).view(torch.int32)
  return[int(v.sum(dtype=torch.int64)),int(v[1 ::3 ].sum(dtype=torch.int64)),int((v[::7 ]&0xFFFF ).sum(dtype=torch.int64))]
class _SplitPull:
  J,NB,QB,P=8 ,3 ,1 <<13 ,32
  def __init__(self,group,dev,hops,move):
    import cuda.bindings.driver as cu
    self.cu,self.dev,self.ws,self.rank,self.move,self.hops,self.mine=cu,dev,group.world_size,group.rank_in_group,int(move),hops,[]
    self.n13,self.n2=hops[0 ].w13[0 ].numel()//8 ,hops[0 ].w2[0 ].numel()//8
    for h in hops:
      if not(h.fast_scales and h.w13.is_contiguous()and h.w2.is_contiguous()and h.w13[0 ].numel()==8 *self.n13
          and h.w2[0 ].numel()==8 *self.n2 and self.n13%2048 ==0 and self.n2%2048 ==0 ):
        raise RuntimeError( "expert layout"if h.fast_scales else "fast_scales")
      row=[]
      for w in(h.w13,h.w2):
        err,base,_=cu.cuMemGetAddressRange(cu.CUdeviceptr(w.data_ptr()))
        err2,hd=cu.cuIpcGetMemHandle(base)if not err else(err,None)
        if err or err2:
          raise RuntimeError( "IPC expert handle: %s %s"%(err,err2))
        row.append((ctypes.string_at(hd.getPtr(),64 ),w.data_ptr()-int(base)))
      self.mine.append((row,torch.cat((h.gs13,h.gs2)).tolist()))
    nb,u8,f32=self.NB,torch.uint8,torch.float32
    self.s13=torch.empty((nb,)+tuple(hops[0 ].w13.shape[1 :]),dtype=u8,device=dev)
    self.s2=torch.empty((nb,)+tuple(hops[0 ].w2.shape[1 :]),dtype=u8,device=dev)
    self.g13,self.g2=torch.zeros((nb,),dtype=f32,device=dev),torch.zeros((nb,),dtype=f32,device=dev)
    self.ones=torch.ones(((1 <<15 )*TOP_K,),dtype=torch.int32,device=dev)
    self.ls0=torch.zeros((1 ,),dtype=torch.int32,device=dev)
  def open(self,allm):
    cu,opened,tab,gt=self.cu,{},[],[]
    for i,h in enumerate(self.hops):
      row,g13,g2=[],[],[]
      for r,m in enumerate(allm):
        for(hb,off),w in zip(m[i][0 ],(h.w13,h.w2)):
          if r!=self.rank and(r,hb)not in opened:
            hh=cu.CUipcMemHandle()
            ctypes.memmove(hh.getPtr(),hb,64 )
            err,p=cu.cuIpcOpenMemHandle(hh,cu.CUipcMem_flags.CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
            if err:
              raise RuntimeError( "IPC open %d: %s"%(r,err))
            opened[(r,hb)]=int(p)
          row.append(w.data_ptr()if r==self.rank else opened[(r,hb)]+off)
        g13+=m[i][1 ][:32 ]
        g2+=m[i][1 ][32 :]
      tab.append(row)
      gt.append(g13+[0.0 ]*(NUM_EXPERTS-len(g13))+g2+[0.0 ]*(NUM_EXPERTS-len(g2)))
    self.tab=torch.tensor(tab,dtype=torch.int64,device=self.dev)
    self.gtab=torch.tensor(gt,dtype=torch.float32,device=self.dev)
    self.stage=[type( "S",(),dict(module=h.module,w13=self.s13,w2=self.s2,gs13=self.g13,gs2=self.g2,
                    num_sms=h.num_sms))()for h in self.hops]
  def routes(self,mod,ids,topw,num_real,T,rows):
    dev,QB=ids.device,self.QB
    valid=rows[:T]<num_real
    cnt=torch.zeros((257 ,),dtype=torch.int32,device=dev)
    cnt.scatter_add_(0 ,torch.where(valid[:,None],ids,NUM_EXPERTS).view(-1 ).long(),self.ones[:T*TOP_K])
    plan=torch.empty((self.J,4 ),dtype=torch.int32,device=dev)
    _split_plan_kernel[(1 ,)](cnt,plan,J=self.J,NB=self.NB,QB=QB,MINQ=768 ,FIX=512 ,CAP=4 ,MOVE=self.move)
    E,B,S,K=plan.unbind(1 )
    hit=(ids[:,:,None]==E)&valid[:,None,None]
    tok=hit.any(1 )
    c=tok.t().contiguous().view(-1 ).cumsum(0 ,dtype=torch.int32).view(self.J,T)
    c=(c-c[:,:1 ]+tok[:1 ].t()).t()
    mv=hit&(tok&(c>K))[:,None,:]
    mine=mv&(B==self.rank)
    has=mine.any(2 )
    myt=has.any(1 )
    dst=torch.where(myt,myt.cumsum(0 )-1 ,QB)
    n=myt.sum(dtype=torch.int32).view(1 )
    ids2=torch.full((QB+1 ,TOP_K),-1 ,dtype=torch.int32,device=dev)
    ids2.index_copy_(0 ,dst,torch.where(has,(mine*S).sum(2 ,dtype=torch.int32),-1 ))
    w2=torch.zeros((QB+1 ,TOP_K),dtype=torch.float32,device=dev).index_copy_(0 ,dst,topw)
    tokl=torch.zeros((QB+1 ,),dtype=torch.int64,device=dev).index_copy_(0 ,dst,rows[:T])
    zb2=torch.zeros((counter_block_size(QB),),dtype=torch.int32,device=dev)
    lid2,pos2=torch.empty_like(ids2[:QB]),torch.empty_like(ids2[:QB])
    mod.moe_ids_to_routes(ids2[:QB],self.ls0,lid2,pos2,zb2[:LOCAL_EXPERTS],n,NUM_EXPERTS)
    return torch.where(mv.any(2 ),-1 ,ids),(plan,tokl[:QB],w2[:QB],lid2,pos2,zb2,n)
  def pull(self,i,plan):
    _split_pull_kernel[(self.J,self.P)](
      self.tab[i],plan,self.rank,self.s13.view(torch.int64),self.s2.view(torch.int64),self.gtab[i],self.g13,
      self.g2,N13=self.n13,N2=self.n2,P=self.P,BLK=2048 ,
    )
  def borrowed(self,hopper,i,p,moe,extra,pre,post,rb=None):
    _,tokl,w2,lid2,pos2,zb2,n=extra
    st,QB,H=self.stage[i],self.QB,D_EXPERT
    mod,mr,nt=st.module,QB*TOP_K+LOCAL_EXPERTS*_hm.MAX_PADDED_ROWS_PER_EXPERT,_hm.max_tiles(QB)
    x=p.new_empty((QB,H))
    _split_rows_kernel[(QB,)](p,tokl,n,x,H=H)
    if rb is not None:
      return _hm.MuseSparkHopperExperts.experts_rb(st,x,pre,lid2,pos2,zb2[:LOCAL_EXPERTS],zb2[LOCAL_EXPERTS:],rb.ib,
                                                   p.shape[0 ]//self.ws,tokl.int(),1 )
    off,rws,nti=(p.new_empty((LOCAL_EXPERTS,),dtype=torch.int32)for _ in range(3 ))
    tiles=p.new_empty((nt,4 ),dtype=torch.int32)
    xt,rrow=p.new_empty((mr,H)),p.new_empty((QB,TOP_K),dtype=torch.int32)
    mod.moe_gather_plan(x,pre,lid2,pos2,zb2[:LOCAL_EXPERTS],xt,rrow,off,tiles,nti[:1 ],rws,
              _hm.MOE_ORDER_BIGGEST_FIRST|(1 <<_hm.MOE_FINE_ORDER_SHIFT))
    inter,y=p.new_empty((mr,_hm.INTERMEDIATE)),p.new_empty((mr,H))
    cn=zb2[LOCAL_EXPERTS:]
    mod.moe_fused(st.w13,st.w2,xt,inter,y,tiles,nti[:1 ],st.gs13,st.gs2,st.num_sms,_hm.MOE_SMEM,
           cn[0 :1 ],cn[1 :1 +nt],1 )
    _split_add_kernel[(QB,)](y,rrow,lid2,w2,post,tokl,n,moe,H=H,num_warps=8 )
  def selftest(self,group,step):
    ws,L,nb,dev=self.ws,len(self.hops),self.NB,self.dev
    test=sorted({0 ,L-1 })
    allc,mine=[None]*ws,{}
    okm=step(lambda:mine.update({i:[_ck(self.hops[i].w13[x])+_ck(self.hops[i].w2[x])for x in range(32 )]for i in test}))
    torch.distributed.all_gather_object(allc,mine if okm else None,group=group.cpu_group)
    if not _min_over_ranks(group,None not in allc):
      return 0
    def plan_for(i,k=0 ):
      rows=[(((self.rank+1 +s+nb*k)%ws)*32 +(5 *s+3 *i)%32 ,self.rank,s,0 )for s in range(nb)]
      return torch.tensor(rows+[(-1 ,-1 ,0 ,0 )]*(self.J-nb),dtype=torch.int32,device=dev)
    def check(i,plan):
      torch.cuda.synchronize()
      for s,(e,*_)in enumerate(plan.tolist()[:nb]):
        if _ck(self.s13[s])+_ck(self.s2[s])!=allc[e//32 ][i][e%32 ]:
          return False
        if float(self.g13[s])!=float(self.gtab[i,e])or float(self.g2[s])!=float(self.gtab[i,256 +e]):
          return False
      return True
    def eager():
      for i in test:
        for k in range(-(-(ws-1 )//nb)):
          self.s13.zero_()
          self.s2.zero_()
          pl=plan_for(i,k)
          self.pull(i,pl)
          if not check(i,pl):
            return False
    def graph():
      pl,g=plan_for(test[-1 ]),torch.cuda.CUDAGraph()
      with torch.cuda.graph(g):
        self.pull(test[-1 ],pl)
      for _ in range(2 ):
        self.s13.zero_()
        self.s2.zero_()
        g.replay()
        if not check(test[-1 ],pl):
          return False
    res={}
    def planner():
      T,k=SPLIT_MIN_T,torch.arange(TOP_K,dtype=torch.int32)
      t=torch.arange(T,dtype=torch.int32)[:,None]
      ids=k*32 +(t*13 +k*5 )%32
      ids[:,1 ]=torch.where(ids[:,0 ]==31 ,30 ,31 )
      ids=ids.to(dev).contiguous()
      topw=torch.full((T,TOP_K),0.125 ,dtype=torch.float32,device=dev)
      nr=torch.full((1 ,),T,dtype=torch.int32,device=dev)
      rows=torch.arange(T,dtype=torch.int64,device=dev)
      own,ex=self.routes(self.hops[0 ].module,ids,topw,nr,T,rows)
      res[ "pl"]=[ex[0 ].tolist(),int((own<0 ).sum()),int((ex[3 ]>=0 ).sum())]
    ok=1
    for f in(eager,graph)+((planner,)if ws*LOCAL_EXPERTS==NUM_EXPERTS else()):
      ok=ok and _min_over_ranks(group,step(f))
    if ok and "pl"in res:
      allp=[None]*ws
      torch.distributed.all_gather_object(allp,res[ "pl"],group=group.cpu_group)
      moved=allp[0 ][1 ]
      ok=_min_over_ranks(group,all(x[0 ]==allp[0 ][0 ]for x in allp)and sum(x[2 ]for x in allp)==moved
                and(moved>0 )==bool(self.move))
    self.s13.zero_()
    torch.cuda.synchronize()
    return ok
  @classmethod
  def setup(cls,group,dev,hops,move):
    res,allm={},[None]*group.world_size
    def step(f):
      try:
        if f()is not False:
          return 1
        e= "check"
      except Exception as x:
        e=x
      res.setdefault( "msg",( "%s: %s"%(f.__name__,e))[:160 ])
      return 0
    def build():
      res[ "sp"]=cls(group,dev,hops,move)
    step(build)
    ok=step(lambda:torch.distributed.all_gather_object(allm,getattr(res.get( "sp"), "mine",None),group=group.cpu_group))
    ok=_min_over_ranks(group,ok and None not in allm and step(lambda:res[ "sp"].open(allm)))
    ok=ok and res[ "sp"].selftest(group,step)
    ws,msgs=group.world_size,[ ""]*group.world_size
    step(lambda:torch.distributed.all_gather_object(msgs,res.get( "msg", ""),group=group.cpu_group))
    bad=[(r,m)for r,m in enumerate(msgs)if m]+[(-1 , "plan agreement")]
    _ARMED[0 ]= "split=%d on %d/%d ranks nb=%d layers=%d move=%d"%(ok,ok*ws,ws,cls.NB,len(hops),int(move))+(
      ""if ok else "; first failing check: rank %d %s"%bad[0 ])
    _CE_LOG.append( "[muse-comm] split=%d rank %d nb=%d layers=%d move=%d %s"%(
      ok,group.rank_in_group,cls.NB,len(hops),int(move),res.get( "msg", "")))
    return res[ "sp"]if ok else None
RB_T=_CHUNK
_RB={}
@triton.jit
def _rb_sync_kernel(ep_ptr, fb_ptr, fl_ptr, me, bump, spin):
  e = tl.load(ep_ptr) + 1
  tl.store(ep_ptr, e)
  for r in tl.static_range(8):
    tl.atomic_xchg(tl.load(fb_ptr + r).to(tl.pointer_type(tl.int32)) + me, e, sem="release", scope="sys")
  r8, e, c = tl.arange(0, 8), e + bump, 0
  while (tl.sum((tl.load(fl_ptr + r8, volatile=True) == e).to(tl.int32), 0) < 8) & (c < spin):
    c = tl.inline_asm_elementwise("nanosleep.u32 200;\nmov.u32 $0, $1;", "=r,r", [c], dtype=tl.int32, is_pure=False, pack=1) + 1
  tl.store(fl_ptr + 8, tl.sum((tl.atomic_add(fl_ptr + r8, 0, sem="acquire", scope="sys") == e).to(tl.int32), 0))
@triton.jit(do_not_specialize=["me", "m"])
def _rb_part_kernel(ib_ptr, ids_ptr, rid_ptr, plan_ptr, w_ptr, pw_ptr, n_ptr, ix_ptr, me, m, H: tl.constexpr):
  # today's rounding points, one (token, ring step q) partial per program, kept in its first slot (patch.lossless.md, route (b))
  i, q, offs, r8 = tl.program_id(0), tl.program_id(1), tl.arange(0, H), tl.arange(0, 8)
  t = me * m + i
  pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
  E, B, valid = tl.load(plan_ptr + 4 * r8), tl.load(plan_ptr + 4 * r8 + 1), t < tl.load(n_ptr)
  al, ab, nb, s = tl.zeros([H], dtype=tl.float32), tl.zeros([H], dtype=tl.float32), 0, i * 0 - 1
  for k in tl.static_range(8):
    ek, rk = tl.load(ids_ptr + t * 8 + k), tl.load(rid_ptr + t * 8 + k)
    mv = rk < 0
    if valid & (ek >= 0) & (tl.where(mv, tl.max(tl.where(E == ek, B, -1), 0), rk // 32) == (me + 1 + q) % 8):
      yk = tl.load(ib_ptr + (i * 8 + k).to(tl.int64) * H + offs, cache_modifier=".cg").to(tl.float32) * pw
      if mv:
        ab += (yk * tl.rsqrt(tl.sum(yk * yk, 0) / H + 1e-8)) * tl.load(w_ptr + t * 8 + k)
        nb += 1
      else:
        al += (yk * tl.rsqrt(tl.sum(yk * yk, 0) / H + 1e-8)) * tl.load(w_ptr + t * 8 + k)
      s = tl.where(s < 0, i * 8 + k, s)
  p = al.to(tl.bfloat16).to(tl.float32)
  if nb > 0:
    p = (p + ab).to(tl.bfloat16).to(tl.float32)
  if s >= 0:
    tl.store(ib_ptr + s.to(tl.int64) * H + offs, p.to(tl.bfloat16))
  tl.store(ix_ptr + i * 8 + q, s)
@triton.jit
def _rb_ring_kernel(ib_ptr, fl_ptr, ix_ptr, out_ptr, H: tl.constexpr):
  # ring me+1..me, one bf16 round per add; a step with no rows adds +0.0 (patch.lossless.md, route (b))
  i, offs = tl.program_id(0), tl.arange(0, H)
  acc = tl.zeros([H], dtype=tl.float32)
  for q in tl.static_range(8):
    s = tl.load(ix_ptr + i * 8 + q)
    p = tl.load(ib_ptr + tl.maximum(s, 0).to(tl.int64) * H + offs, mask=(offs >= 0) & (s >= 0), other=0.0).to(tl.float32)
    acc = p if q == 0 else (acc + p).to(tl.bfloat16).to(tl.float32)
  tl.store(out_ptr + i.to(tl.int64) * H + offs, tl.where(tl.load(fl_ptr + 8) == 8, acc, float("nan")).to(tl.bfloat16))
class _RBox:
  spin=1 <<18
  def __init__(self,f):
    import cuda.bindings.driver as cu
    g,dev=f.slice_group,f.local_start.device
    self.cu,self.ws,self.rank,self.nb=cu,g.world_size,g.rank_in_group,RB_T*D_EXPERT*2
    if self.ws*LOCAL_EXPERTS!=NUM_EXPERTS or int(f.local_start)!=self.rank*LOCAL_EXPERTS:
      raise RuntimeError( "expert layout")
    self.x=torch.zeros((self.nb//2 +2048 ,),dtype=torch.bfloat16,device=dev)
    self.inbox,self.fl=self.x[:self.nb//2 ].view(-1 ,D_EXPERT),self.x[self.nb//2 :].view(torch.int32)
    err,base,_=cu.cuMemGetAddressRange(cu.CUdeviceptr(self.x.data_ptr()))
    err2,h=cu.cuIpcGetMemHandle(base)if not err else(err,None)
    if err or err2:
      raise RuntimeError( "IPC inbox: %s %s"%(err,err2))
    self.handle=(ctypes.string_at(h.getPtr(),64 ),self.x.data_ptr()-int(base))
    self.ep,self.sc=torch.zeros((1 ,),dtype=torch.int32,device=dev),torch.empty((D_EXPERT,),dtype=torch.bfloat16,device=dev)
    self.noplan=torch.full((8 ,4 ),-1 ,dtype=torch.int32,device=dev)
  def open(self,hs):
    _OCE.open(self,hs)
    self.ib=torch.tensor(self.ptrs+[self.sc.data_ptr()],dtype=torch.int64,device=self.x.device)
    self.fb=self.ib[:8 ]+self.nb
  def combine(self,ids,rid,plan,topw,pw,n,m,fb=None,bump=0 ):

    cu,out=self.cu,torch.empty((m,D_EXPERT),dtype=torch.bfloat16,device=ids.device)
    if cu.cuStreamWriteValue32(cu.CUstream(torch.cuda.current_stream().cuda_stream),cu.CUdeviceptr(self.fl.data_ptr()+64 ),0 ,0 )[0 ]:
      raise RuntimeError( "rb fence")
    _rb_sync_kernel[(1 ,)](self.ep,self.fb if fb is None else fb,self.fl,self.rank,bump,self.spin)
    ix=torch.empty((m,8 ),dtype=torch.int32,device=ids.device)
    _rb_part_kernel[(m,8 )](self.inbox,ids,rid,plan,topw,pw,n,ix,self.rank,m,H=D_EXPERT,num_warps=8 )
    _rb_ring_kernel[(m,)](self.inbox,self.fl,ix,out,H=D_EXPERT,num_warps=8 )
    return out
  def run(self,f,sp,p,ids,topw,n,rb):
    hop,T=f.hop,p.shape[0 ]
    m,mod=T//self.ws,hop.module
    if rb is None:
      rid,ex=(ids,None)if sp is None else sp.routes(mod,ids,topw,n,T,f.rows)
      lid,pos,zb=torch.empty_like(ids),torch.empty_like(ids),torch.zeros((counter_block_size(T),),dtype=torch.int32,device=p.device)
      mod.moe_ids_to_routes(rid,f.local_start,lid,pos,zb[:LOCAL_EXPERTS],n,NUM_EXPERTS)
      self.rt=rid,ex,lid,pos,zb
    rid,ex,lid,pos,zb=self.rt
    for z in(zb,)+(()if ex is None else(ex[5 ],)):
      z[LOCAL_EXPERTS:].zero_()
    a=(p,f.g_pre_expert)+((f.g_post_expert,)if rb is None else())+(lid,pos,zb[:LOCAL_EXPERTS],zb[LOCAL_EXPERTS:])
    moe=hop.experts_from_routes(*a,topw)if rb is None else hop.experts_rb(*a,self.ib,m)
    if sp is not None:
      sp.pull(f._split_i,ex[0 ])
      sp.borrowed(hop,f._split_i,p,moe,ex,f.g_pre_expert,f.g_post_expert,rb)
    if rb is None:
      return moe
    return self.combine(ids,rid,self.noplan if sp is None else ex[0 ],topw,f.g_post_expert,n,m)
  def selftest(self,f,sp,step):
    group,ws,me,dev,T,res=f.slice_group,self.ws,self.rank,self.ep.device,_hm.MOE_LARGE_T,{}
    m,g,bias=T//ws,torch.Generator(device=dev),torch.zeros((NUM_EXPERTS,),device=dev)
    g.manual_seed(1119 )
    bias[:4 ]=2.0
    p=(torch.randn((T,D_EXPERT),generator=g,device=dev)*0.5 ).bfloat16()
    ids=torch.topk(torch.rand((T,NUM_EXPERTS),generator=g,device=dev)+bias,TOP_K,1 )[1 ].int()
    topw,n=torch.rand((T,TOP_K),generator=g,device=dev),torch.full((1 ,),T-37 ,dtype=torch.int32,device=dev)
    def warm():
      o=self.combine(ids,ids,self.noplan,topw,f.g_post_expert,n,m,torch.full((8 ,),self.fl.data_ptr()+128 ,device=dev),1 <<20 )
      return int(self.fl[8 ])==0 and bool(o.isnan().all())
    def base():
      res[ "p"]=self.run(f,sp,p,ids,topw,n,None).view(torch.int32).cpu()
    def ref():
      ps=[torch.empty_like(res[ "p"])for _ in range(ws)]
      torch.distributed.all_gather(ps,res[ "p"],group=group.cpu_group)
      acc=ps[(me+1 )%ws][me*m:][:m].view(torch.bfloat16).float()
      for q in range(2 ,ws+1 ):
        acc=(acc+ps[(me+q)%ws][me*m:][:m].view(torch.bfloat16).float()).bfloat16().float()
      res[ "r"]=acc.bfloat16().view(torch.int16)
    def fill():
      self.inbox.fill_(float( "nan"))
      torch.cuda.synchronize()
    def check(o):
      torch.cuda.synchronize()
      return torch.equal(o.view(torch.int16).cpu(),res[ "r"])
    graph=torch.cuda.CUDAGraph()
    def capture():
      with torch.cuda.graph(graph):
        res[ "g"]=self.run(f,sp,p,ids,topw,n,self)
    def replay():
      res[ "g"].zero_()
      graph.replay()
      return check(res[ "g"])
    ok=1
    for fn in(warm,base,ref,fill,lambda:check(self.run(f,sp,p,ids,topw,n,self)),capture,fill,replay,fill,replay):
      ok=ok and _min_over_ranks(group,step(fn))
    graph.reset()
    self.__dict__.pop( "rt",None)
    return ok
  @classmethod
  def setup(cls,fs,sp):
    f,res=fs[0 ],{}
    group,hs=f.slice_group,[None]*f.slice_group.world_size
    def step(fn):
      try:
        if fn()is not False:
          return 1
        e= "check"
      except Exception as x:
        e=x
      res.setdefault( "msg",( "%s: %s"%(fn.__name__,e))[:160 ])
      return 0
    def build():
      res[ "rb"]=cls(f)
    step(build)
    ok=step(lambda:torch.distributed.all_gather_object(hs,getattr(res.get( "rb"), "handle",None),group=group.cpu_group))
    ok=_min_over_ranks(group,ok and None not in hs and step(lambda:res[ "rb"].open(hs)))
    ok=ok and res[ "rb"].selftest(f,sp,step)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    _CE_LOG.append( "[muse-comm] yrow=%d rank %d %s"%(ok,group.rank_in_group,res.get( "msg", "")))
    return res[ "rb"]if ok else None
def _split_setup(fasts):
  mode=envs.SGLANG_MUSE_SPARK_LIVE_SPLIT.get()
  fs=[f for f in fasts if f is not None and f.ready and f.seq_par and f.route_rows and not f.stock]
  if not mode or not fs or fs[0 ].slice_group.world_size*LOCAL_EXPERTS!=NUM_EXPERTS:
    if not _SPLIT:
      _ARMED[0 ]= "split=0: not set up (mode %s, %d split layers, tp %s)"%(mode,len(fs),fs and fs[0 ].slice_group.world_size)
    return
  dev=fs[0 ].layer.self_attn.qkv_proj.weight.device
  if dev.index in _SPLIT:
    return
  sp=_SPLIT[dev.index]=_SplitPull.setup(fs[0 ].slice_group,dev,[f.layer.mlp.experts.hopper for f in fs],mode==1 )
  for i,f in enumerate(fs if sp else()):
    f._split_i=i
def _min_over_ranks(group,v)->int:
  flag=torch.tensor([int(bool(v))],dtype=torch.int32)
  try:
    torch.distributed.all_reduce(flag,op=torch.distributed.ReduceOp.MIN,group=group.cpu_group)
  except Exception:  # noqa: BLE001
    return 0
  return int(flag)
def _copy8(dst:torch.Tensor,src:torch.Tensor)->None:
  dst.view(torch.int64).copy_(src.view(torch.int64))
def _stock_sp_setup(fasts):
  for f in[f for f in fasts if f is not None and f.stock]:
    g,nx=get_parallel().tp_group,f.next_fast
    try:
      ok=f.ready and f.seq_par and f.route_rows and nx is not None and not nx.stock and nx.ready
      ok=ok and nx.hop.module is not None
    except Exception as e:  # noqa: BLE001
      print( "[muse-comm] stsp rank %d: %s: %s\n"%(g.rank_in_group,type(e).__name__,e),end= "",flush=True)
      ok=False
    ok=_min_over_ranks(g,ok)
    f.ready=f.ready and bool(ok)
    _CE_LOG.append( "[muse-comm] stsp=%d rank %d layer %d"%(ok,g.rank_in_group,f.layer.layer_idx))
def prepare_o_stream(fasts):
  _stock_sp_setup(fasts)
  _split_setup(fasts)
  fs=[f for f in fasts if f is not None and f.ready and f.seq_par and f.route_rows and not f.stock]
  d=fs[0 ].local_start.device.index if fs and fs[0 ].slice_group.world_size==8 else None
  if d is not None and d not in _RB:
    _RB[d]=_RBox.setup(fs,_SPLIT.get(d)if fs[0 ]._split_i is not None else None)
  fasts=[f for f in fasts if f is not None and f.ready and f.seq_par and "o"in f.gemms and f.o_bufs is None]
  if not fasts or not envs.SGLANG_MUSE_SPARK_HOPPER_PREFILL_O_STREAM.get():
    return
  group,bufs=fasts[0 ].slice_group,None
  ws=group.world_size
  try:
    wts=[f.layer.self_attn.o_proj.weight for f in fasts if f.slice_group is group]
    if ws*Q_SIZE==HIDDEN and len(wts)==len(fasts)and all(
        w.shape==(HIDDEN,Q_SIZE)and w.dtype==torch.bfloat16 and w.is_contiguous()for w in wts
    ):
      gemm=LtGemm(_LT_RULES[ "o_full"],torch.bfloat16)
      g=torch.empty((ws*HIDDEN,Q_SIZE),dtype=torch.bfloat16,device=wts[0 ].device)
      bufs=(g,torch.empty((HIDDEN,HIDDEN),dtype=torch.bfloat16,device=g.device))
  except Exception:
    bufs=None
  if not _min_over_ranks(group,bufs is not None):
    return
  for f in fasts:
    f.o_bufs=bufs
    f.gemms[ "o_full"]=gemm
  nx=[f for f in fasts if f.next_fast in fasts]
  ow=_OWeightCE.setup(group,bufs[1 ].device,[f.next_fast.layer.self_attn.o_proj.weight for f in nx],bufs[1 ])if nx else None
  for i,f in enumerate(nx if ow else()):
    f._ow=(ow,i)
  _O2[bufs[1 ].device.index]=_OCE.setup(group,bufs[1 ].device)
@eager_on_graph
def _eager_attention(fast:MuseSparkHopperPrefill,qkv:torch.Tensor,q8:torch.Tensor,og:torch.Tensor)->None:
  if _CE_LOG and not torch.cuda.is_current_stream_capturing():
    print(_CE_LOG.pop()+ "\n",end= "",flush=True)
  forward_batch=get_forward_batch()
  n=attention_query_tokens(forward_batch,forward_batch.global_num_token_non_padded_cpu)
  if n==0 :
    og.zero_()
    return
  backend=get_attn_backend()
  layer=fast.layer.self_attn.attn
  dev=qkv.device
  att=torch.empty((n,Q_SIZE),dtype=torch.bfloat16,device=dev)
  with attention_input_scope(forward_batch,att,n,n,{},cache_tokens=n):
    k8=torch.empty((n,128 ),dtype=torch.uint8,device=dev)
    v8=torch.empty((n,128 ),dtype=torch.uint8,device=dev)
    fast.hop.module.qk_prep(
        qkv[:n],forward_batch.positions,fast.rows,fast.cos_sin,q8,k8,v8,fast.rope
    )
    backend.token_to_kv_pool.set_kv_buffer(
        layer,
        KVWriteLoc.for_layer(forward_batch,layer,swa_loc=backend.forward_metadata.swa_out_cache_loc),
        k8.view(FP8).view(n, 2, 64),
        v8.view(FP8).view(n, 2, 64),
        layer.k_scale,
        layer.v_scale,
    )
    q = q8[:n].view(FP8).view(n, 16, 64)
    if fast.kv_gather and n>=KV_GATHER_MIN_ROWS and len(forward_batch.extend_seq_lens_cpu)==1 :
      out=_gathered_attention(backend,layer,forward_batch,q,att)
    else:
      out=backend.forward(q,None,None,layer,forward_batch,save_kv_cache=False)
    rms_norm_gate(
        out.reshape(n,Q_SIZE),qkv[:n,QKV_SIZE-Q_SIZE:],head_dim=64 ,
        eps=fast.layer.self_attn.norm_eps,out=og[:n],
    )
  if og.shape[0 ]>n:
    og[n:].zero_()
KV_GATHER_MIN_ROWS = 8192
@triton.jit(do_not_specialize=["n"])
def _kv_gather_kernel(k, v, k_stride, v_stride, slots, k_out, v_out, n, BLOCK: tl.constexpr):
    """k_out[r] = k[slots[r]], v_out[r] = v[slots[r]] for r < n; a row is one token's K or V (128 B = 16 x int64)."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = (r < n)[:, None]
    s = tl.load(slots + r, mask=r < n).to(tl.int64)[:, None]
    c = tl.arange(0, 16)[None, :]
    tl.store(k_out + r[:, None] * 16 + c, tl.load(k + s * k_stride + c, mask=m), mask=m)
    tl.store(v_out + r[:, None] * 16 + c, tl.load(v + s * v_stride + c, mask=m), mask=m)
def _gathered_attention(backend,layer,forward_batch,q,att):
  n,win,md=q.shape[0 ],layer.sliding_window_size,backend.forward_metadata
  prefix=forward_batch.extend_prefix_lens_cpu[0 ]
  s0=max(0 ,prefix-win)//160 *160 if win>=0 else 0
  pt=md.swa_page_table if win>=0 and backend.use_sliding_window_kv_pool else md.page_table
  L=prefix+n-s0
  k,v=(x.view(torch.int64)for x in backend.get_paged_mha_kv_cache(layer))
  buf=torch.empty((2 ,backend.req_to_token.shape[1 ],16 ),dtype=torch.int64,device=q.device)
  _kv_gather_kernel[(triton.cdiv(L,64 ),)](k,v,k.stride(0 ),v.stride(0 ),pt[0 ,s0:],buf[0 ],buf[1 ],L,BLOCK=64 )
  kv = buf[:, :L].view(FP8).view(2, 1, L, 2, 64)
  flash_attn_with_kvcache(
      q,kv[0 ],kv[1 ],cache_seqlens=md.cache_seqlens_int32-s0 if s0 else md.cache_seqlens_int32,
      cu_seqlens_q=md.cu_seqlens_q,max_seqlen_q=n,softmax_scale=layer.scaling,causal=True,
      window_size=(win,0 )if win>=0 else(-1 ,-1 ),softcap=layer.logit_cap,num_splits=backend.num_splits,
      out=att.view(n,16 ,64 ),
  )
  return att