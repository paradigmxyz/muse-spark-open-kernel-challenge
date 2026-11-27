import torch
from .. import ExpertEngine,ExpertLayout,KernelOp,eplb,r6_moe,register,sm90
def _encode(experts):
	n,slots,dev=r6_moe.NLOC,r6_moe.NLOC+eplb.REPLICAS,experts.gate_up_proj.device
	w13,w2= (torch.zeros((slots,k*r6_moe.D//256,64,r6_moe.UNIT),dtype=torch.uint8,device=dev) for k in (2,1))
	gs,gs2=r6_moe.global_scales(experts.gate_up_proj_weight_scale_2.data,experts.down_proj_weight_scale_2.data)
	r6_moe.encode_experts(experts.gate_up_proj.data,experts.gate_up_proj_weight_scale.data,w13[:n],r6_moe.w13_rows(dev))
	r6_moe.encode_experts(experts.down_proj.data,experts.down_proj_weight_scale.data,w2[:n])
	return eplb.layout_tensors(w13,w2,gs,gs2)
def _layer_supported(experts):
	return experts.num_local_experts==r6_moe.NLOC and experts.top_k==r6_moe.TOPK and experts.hidden_size==r6_moe.D and experts.intermediate_size_per_partition==r6_moe.D
def _route(module,topk_ids,experts):
	sl=experts.tensor("r6e_w13").shape[0]
	pr,rep=experts.tensor("r6e_prim"),experts.tensor("r6e_rep")
	sp=r6_moe.eplb_split(topk_ids,experts.tensor("r6e_load"),experts.local_start//r6_moe.NLOC)
	st=sl*(experts.local_start//r6_moe.NLOC)
	return r6_moe.route_r6(topk_ids,st,sl,pr,rep,sp)
def _forward(module,x,topk_ids,topk_scores,experts,routes=None):
	routes=routes or _route(module,topk_ids,experts)
	w13=experts.tensor("r6e_w13")
	return r6_moe.moe_r6(
		x,topk_ids,topk_scores,w13,experts.tensor("r6e_w2"),experts.tensor("r6e_gs13"),experts.tensor("r6e_gs2"),
		experts.norm_weight,w13.shape[0]*(experts.local_start//r6_moe.NLOC),r6_moe.sp_partial_out(x),routes=routes)
register(ExpertLayout(name="r6",encode=_encode,supports_layer=_layer_supported))
register(ExpertEngine(name="r6_eplb",layout="r6",build=r6_moe.build,forward=_forward,route=_route,supports=sm90,supports_layer=r6_moe.norm_supported))
MAX_TOKENS,SP_MAX_TOKENS,_ROWS=1023,2048,8184
_workspaces= {}
def _build_verify():
	return r6_moe.load_ext("muse_spark_r6_verify","r6_verify.cu")
def _workspace(dev):
	ws=_workspaces.get(dev.index)
	if ws is None:
		b=torch.empty((16384,r6_moe.D),dtype=torch.bfloat16,device=dev)
		ws=_workspaces[dev.index]= (b[:_ROWS],b[_ROWS:2*_ROWS],torch.empty((_ROWS,),dtype=torch.int32,device=dev),
			torch.zeros((256,),dtype=torch.int32,device=dev),torch.empty((288,),dtype=torch.uint8,device=dev),b,torch.empty((34112,),dtype=torch.int32,device=dev))
	return ws
def _route_verify(module,topk_ids,experts):
	T,ws=topk_ids.shape[0],_workspace(topk_ids.device)
	id32,sl,me=topk_ids.to(torch.int32).contiguous(),experts.tensor("r6e_w13").shape[0],experts.local_start//r6_moe.NLOC
	if T<=MAX_TOKENS:module.plan(id32,experts.tensor("r6e_rep"),sl,me,ws[4]); return (ws[4],)
	st=r6_moe.route_store_for(T)
	if T<=SP_MAX_TOKENS and st is not None:module.plan_sp(id32,experts.tensor("r6e_rep"),sl,me,ws[4],experts.tensor("r6e_load"),ws[6],T//st.world); return ws[4],ws[6],st
	return _route(r6_moe.build(),topk_ids,experts)
def _forward_verify(module,x,topk_ids,topk_scores,experts,routes=None):
	T,dev=x.shape[0],x.device
	out=r6_moe.sp_partial_out(x)
	if T==0: return out
	ws,pw,G=_workspace(dev),r6_moe._post_weight(experts.norm_weight),r6_moe._num_sms(dev)
	t4=tuple(experts.tensor("r6e_"+k) for k in ("w13","w2","gs13","gs2"))
	if T<=MAX_TOKENS:
		pl= (routes or _route_verify(module,topk_ids,experts))[0]
		module.run(*t4,x.contiguous(),topk_ids.to(torch.int32).contiguous(),topk_scores.float().contiguous(),pw,*ws[:4],out,G,pl.view(torch.uint8),routes is not None)
		return out
	st=r6_moe.route_store_for(T)
	if T<=SP_MAX_TOKENS and st is not None:
		pl,wsi,st=routes if routes is not None and len(routes)==3 and routes[2] is st else _route_verify(module,topk_ids,experts)
		r6_moe.sp_early_gather_join()
		module.run_sp(*t4,x.contiguous(),ws[5],wsi,pl.view(torch.uint8),st.peer,G)
		st.handle.barrier(channel=0);S=T//st.world;out=r6_moe.sp_partial_out(x)[:S]
		sc=topk_scores if topk_scores.shape[0]==S else topk_scores[st.rank*S: (st.rank+1)*S]
		r6_moe.build().combine(st.slots[:S*8],st.rpos[:S*8] if r6_moe.shard_rpos is None else r6_moe.shard_rpos,sc.float().contiguous(),pw,out)
		return out
	return _forward(r6_moe.build(),x,topk_ids,topk_scores,experts,routes=routes)
register(ExpertEngine(name="r6_verify",layout="r6",build=_build_verify,forward=_forward_verify,route=_route_verify,max_tokens=SP_MAX_TOKENS,priority=1,supports=sm90,supports_layer=r6_moe.norm_supported))
_ROUTES= {
	(2304,8192): ((32,0,0),(48,2,64),(64,2,0),(80,2,64)),
	(512,8192): ((32,1,8),(72,1,32),(96,1,2),(120,2,0),(288,2,2)),
	(1024,4096): ((32,2,8),(64,1,0),(96,1,2),(120,1,0),(240,2,0)),
	(1280,8192): ((16,0,0),(40,1,0),(80,2,2)),
	(8192,3584): ((32,0,0),),
	(2048,8192): ((32,0,0),(64,2,0)),
	(256,8192): ((16,0,0),(32,1,8),(288,1,2)),
	(8192,1024): ((16,0,0),(32,1,24),(48,1,80),(56,2,88)),
}
def _build_gemm():
	return r6_moe.load_ext("muse_spark_stream_gemm","stream_gemm.cu")
def _tile(t):
	n=-(-t//96)
	return (-(-t//n)+7)//8*8
_SPLIT= (512,8192),(1024,4096)
def _split(t,n=512):
	if (40 if n==1024 else 16)<=t<= (288 if n==1024 else 768) and not (n==512 and 48<=t<=72):
		if t<=128: return 1,(t+7)//8*8
		d=2 if t<=288 else -(-t//(96 if t<=384 else 144))
		return 2,128 if t==512 else (-(-t//d)+7)//8*8
def _forward_gemm(module,x,weight,out=None):
	t=x.shape[0]
	ro=next((r for r in _ROUTES.get(tuple(weight.shape),()) if t<=r[0]),None)
	if ro is None: return _pin(module,x,weight,out)
	if (x.ndim!=2 or x.shape[1]!=weight.shape[1] or t%8 or {x.dtype,weight.dtype}!= {torch.bfloat16}
		or x.stride(1)!=1 or x.stride(0)%8 or not weight.is_contiguous()
		or (x.data_ptr()|weight.data_ptr()| (0 if out is None else out.data_ptr()))& (15 if ro[1] else 31)
		or not (ro[1] or x.is_contiguous()) or not (out is None or out.is_contiguous() and out.dtype==x.dtype)):
		return None
	if out is None: out=torch.empty((t,weight.shape[0]),dtype=x.dtype,device=x.device)
	sp=tuple(weight.shape) in _SPLIT and _split(t,weight.shape[0])
	if sp:
		module.run(x,weight,out,sp[0],1|8|32,sp[1])
		return out
	if not ro[1]:
		from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as w
		return w.run_warp_splitk_dense(x,weight.t(),out,True,w.default_tactic(t,*weight.shape))
	module.run(x,weight,out,ro[1],1|ro[2],_tile(t))
	return out
def _router(module,x,weight):
	t=x.shape[0]
	if t%8 or t>768 or x.dtype!=torch.bfloat16 or not x.is_contiguous() or tuple(weight.shape)!= (512,8192): return None
	tt,nm=_tile(t),1 if t<=96 else 2
	out=torch.empty((t,256),dtype=torch.float32,device=x.device)
	sp=_split(t)
	if sp:
		module.run(x,weight,out,sp[0],4|8|32,sp[1])
		return out
	fl= (141 if torch.cuda.is_current_stream_capturing() else 4) if t<=32 else 36 if t<=72 else 6 if t>112 else 4
	module.run(x,weight,out,nm,fl,tt)
	return out
def _conv(module,x,delta,base,block_size,norm=None,residual=None):
	from sglang.srt.layers.layernorm import RMSNorm
	if (x.ndim!=2 or x.shape[1]!=8192 or {x.dtype,delta.dtype,base.dtype}!= {torch.bfloat16} or not x.is_contiguous()
		or delta.shape[1:]!= (2,512) or delta.stride()[1:]!= (512,1) or base.shape!= (2,8192) or not base.is_contiguous()
		or (x.data_ptr()|base.data_ptr())&15 or block_size&block_size-1 or norm and (type(norm) is not RMSNorm
		or residual.shape!=x.shape or not residual.is_contiguous() or residual.data_ptr()&15)):
		return None
	out=torch.empty_like(x)
	module.grouped_conv(x,delta,base,out,block_size,*(residual,norm.weight,norm.variance_epsilon) if norm else (None,None,0))
	return (out,residual) if norm else out
def _ar_conv_norm(module,x,delta,base,res,norm):
	from sglang.srt.runtime_context import get_parallel
	c=get_parallel().tp_group.ca_comm
	out=torch.empty_like(x)
	p= [c.rank,c.max_push_size,c._push_multicast_ptr]+ [w.data_ptr() for w in c._push_workspaces]
	if c._mc_stage is not None and x.data_ptr()==c._mc_stage.data_ptr(): p= [c.rank,0,c.all_reduce_rows(x).data_ptr()]
	module.ar_conv_norm(x,delta,base,res,norm.weight,out,norm.variance_epsilon,c._push_counter,p)
	return out
def _topk(module,x,start=None,mul=1.0,cap=0.0):
	if start is None: return module.merge_topk(x,mul,cap)
	if x.dtype==torch.bfloat16 and x.is_contiguous() and 16<=x.shape[1]<=28672 and x.shape[1]%8==0 and x.data_ptr()%16==0: return module.topk16(x,start)
for name,op,forward,min_tokens in (("stream_gemm","bf16_stream_gemm",_forward_gemm,8),
	("stream_gemm_router","router_split2",_router,9),("stream_gemm_conv","dflash_grouped_conv",_conv,8),
	("stream_gemm_arnorm","dflash_ar_conv_norm",_ar_conv_norm,8),("stream_gemm_topk","dflash_topk",_topk,1)):
	register(KernelOp(name=name,op=op,build=_build_gemm,forward=forward,min_tokens=min_tokens,max_tokens=768 if op=="router_split2" else 288,supports=sm90))
_PINS= {
	(25256,8192): ((1,8,448,1,5,1,0),(9,24,450,1,5,1,0),(25,48,450,1,2,1,1),(49,64,214,0,2,1,0),(65,80,452,1,2,1,1),(81,96,458,1,2,1,1),(97,128,165,2,4,1,0),(129,160,465,5,3,1,1),(161,192,209,5,3,1,1),(193,256,31,4,5,1,1),(257,288,406,1,5,1,0),(352,384,209,5,2),(480,512,23,5,3),(1000,1024,23,4,3,1)),
	(8192,8192): ((120,128,18,2,5,1),(184,192,33,7,5,1),(248,256,20,0,5,1),(352,384,31,4,2,1),(480,512,24,4,2),(704,768,32,5,2,1),(1000,1024,23,5,5),(1216,1280,502,5,2),(2049,2176,419,5,3),(7168,7168,504,5,3)),
	(4096,8192): ((120,128,124,0,4,1),(168,192,164,0,2),(232,256,18,0,2,1),(352,384,28,4,2,1),(512,544,405,5,3,1),(704,768,32,5,3),(960,1024,23,5,3),(1216,1280,176,5,3)),
	(8192,4096): ((184,192,33,7,5,1),(352,384,32,5,2,1),(704,768,32,5,2,1),(7168,7168,201,2,5)),
	(2304,8192): ((200,216,317,1,2),(232,256,124,0,2),(352,384,17,1,2),(464,512,183,0,2,1),(752,768,165,4,2,1),(2160,2176,470,5,3,1),(7168,7168,503,7,5)),
	(8192,1024): ((64,64,317,1,2),(248,256,20,4,2),(352,384,33,1,2),(464,512,20,1,2,1),(704,768,20,1,2),(960,1024,20,0,3)),
	(512,8192): ((352,384,17,2,4,4),(464,512,18,0,2,4),(1008,1024,318,1,4),(2160,2176,323,3,2,1),(7040,7168,414,7,5)),
	(1024,4096): ((304,384,315,1,2,1),(608,640,26,1,4),(704,768,164,2,9,1),(960,1024,18,0,2)),
	(7168,8192): ((8,24,164,2,4,1,0),(40,48,164,2,4,1,0),(192,192,33,1,5,1,0),(224,256,165,4,2,1,1),(288,288,406,5,5,1,1),(960,1024,165,0,3)),
	(8192,3584): ((64,64,164,2,2,1,1),(112,112,18,5,2,1,0),(144,144,317,1,2,1,0),(176,192,33,5,2,1,0),(224,224,20,0,2,1,1),(288,288,406,7,5,1,0),(7168,7168,201,2,5),(57344,57344,201,2,2)),
	(1280,8192): ((144,192,18,4,2,4),(232,256,135,0,2,4),(288,288,33,5,2,4)),
	(2048,8192): ((120,128,12,2,5),(184,192,315,1,2,1),(232,256,15,0,2,1))}
def _pin(module,x,weight,out=None,dtype=torch.bfloat16,s=1.0):
	rows,ws=x.shape[0],tuple(weight.shape)
	p=None if ws== (25256,8192) and dtype!=torch.float32 and 240<rows<=288 else next((r[2:] for r in _PINS.get(ws,()) if r[0]<=rows<=r[1]),None)
	if (p is None or x.shape!= (rows,weight.shape[1]) or x.stride(1)!=1 or 1 not in weight.stride()
		or {x.dtype,weight.dtype}!= {torch.bfloat16} or out is not None
		and (out.shape!= (rows,weight.shape[0]) or out.stride(1)!=1 or out.dtype!=dtype)):
		return None
	out=x.new_empty((rows,weight.shape[0]),dtype=dtype) if out is None else out
	return out if module.lt_mm(x,weight,out,p,s) else None
def _mm(module,a,b,out=None,out_dtype=torch.bfloat16,s=1.0):
	y=_pin(module,a,b.t(),out,out_dtype,s)
	if y is None:
		y=torch.mm(a,b,out=out) if out_dtype==torch.bfloat16 else torch.mm(a,b,out_dtype=out_dtype,out=out)
		if s!=1.0:y.mul_(s)
	return y
for name,op,forward,prio in (("lt_mm","lt_mm",_mm,0),("lt_pin","bf16_stream_gemm",_pin,-1)):
	register(KernelOp(name=name,op=op,build=_build_gemm,forward=forward,priority=prio,supports=sm90))
_PINS[2304,8192]+=(88,96,315,1,2),(104,112,316,1,2),(115,128,80,0,5),(136,144,315,1,2),(160,168,316,1,2),(176,192,15,0,2),(224,224,134,2,9)
_PINS[8192,1024]+=(72,72,317,1,2),(104,128,18,0,2),(144,144,317,1,2)
_PINS[8192,8192]+=(448,448,414,5,2),(640,640,502,7,2),(832,832,414,5,2),(896,896,414,5,2)
_PINS[8192,4096]+=(448,448,414,5,5),(640,640,502,5,5),(896,896,414,5,5),(2160,2176,419,5,3)
_PINS[4096,8192]+=(224,224,18,0,3,1),(257,272,323,1,2,1,1),(288,288,33,5,2,1,1),(321,336,33,5,2,1),(416,416,20,5,2,1,1)
_PINS[2304,8192]+=(576,576,33,5,2),(1280,1280,31,6,5),(385,400,323,1,2,1,1),(401,448,18,0,2,1,1),(513,544,33,5,2,1,1),(673,736,165,4,2,1),(816,816,20,5,2,1,1),(1536,1536,218,6,5,1)
