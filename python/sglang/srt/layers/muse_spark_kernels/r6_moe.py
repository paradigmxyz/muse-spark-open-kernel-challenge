import functools
import os
import torch
from sglang.srt.layers.layernorm_sp import sp_early_gather_join
from sglang.srt.runtime_context import get_forward,get_parallel
D=4096
NLOC=32
TOPK=8
UNIT=9216
GS_FIX=128.0
POST_EPS=1e-8
X_SHIFT=2
E5_BIAS=16
CSRC=os.path.join(os.path.dirname(os.path.abspath(__file__)),"csrc")
CUDA_FLAGS= ["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"]
CFLAGS= ["-O3","-std=c++20"]
def load_ext(name,source,*flags):
	from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery
	from flashinfer.jit.env import CUTLASS_INCLUDE_DIRS
	gm= ["-I"+str(CUTLASS_INCLUDE_DIRS[0]),"-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED","-include","cute/arch/mma_sm90.hpp"]
	return load_extension_with_recovery(name,[os.path.join(CSRC,source)],extra_cflags=CFLAGS,extra_cuda_cflags=CUDA_FLAGS+gm+list(flags))
@functools.cache
def build_bf16():
	return load_ext("muse_spark_r6c_moe","r6_moe.cu","-DR6_BF16")
@functools.cache
def build():
	return load_ext("muse_spark_r6_moe_psilu","r6_moe.cu")
_POS= {(0,0): (6,7,8,15),(0,1): (22,23,24,31),(1,0): (28,29,30,5),(1,1): (12,13,14,21),(2,0): (25,26,27,2),(2,1): (9,10,11,18),(3,0): (3,4,0,1),(3,1): (19,20,16,17)}
def encode_rows(wq,sf,src=None):
	if src is not None: wq,sf=wq[src],sf[src]
	R=wq.shape[0]
	co=torch.stack((wq&15,wq>>4),-1).view(R,256,16)
	v=sf.float()
	if not torch.isfinite(v).all(): raise ValueError("non-finite block scale")
	neg,ze=v<0,v==0
	co=torch.where(neg[...,None],co^8,co)
	co=torch.where(ze[...,None],torch.zeros_like(co),co)
	a=torch.where(ze,torch.ones_like(v),v.abs())
	m,ex=torch.frexp(a)
	E=ex-1
	M3f= (m*2-1)*8
	M3=M3f.round().to(torch.int32)
	if not torch.equal(M3.float(),M3f) or int(E.min())+E5_BIAS<0 or int(E.max())+E5_BIAS>31: raise ValueError("scale outside the E5M3 re-encoding")
	sb= (E+E5_BIAS<<3|M3).to(torch.uint8)
	MB=R//256
	C=co.view(MB,4,4,2,8,64,4,2,4,2)
	C=C.permute(0,5,1,2,4,8,6,7,3,9).contiguous()
	C=C.view(MB,64,4,4,8,4,4,4,2).to(torch.int64)
	wo=torch.zeros(C.shape[:7],dtype=torch.int64,device=C.device)
	for P in range(4):
		for L in range(2):
			x=C[...,P,L]
			for bit,pos in enumerate(_POS[P,L]): wo|= (x>>bit&1)<<pos
	wo=torch.where(wo>=2**31,wo-2**32,wo).to(torch.int32)
	fp4=wo.contiguous().view(MB,64,4,512).view(torch.uint8)
	S=sb.view(MB,4,4,2,8,64,4).permute(0,5,1,2,4,6,3).contiguous().view(MB,64,4,256)
	return torch.cat((fp4,S),dim=3).contiguous().view(MB,64,UNIT)
def encode_bf16(w,src=None):
	w=w if src is None else w[src]
	MB=w.shape[0]//256
	w=w.view(MB,4,4,2,8,64,4,2,4,2)
	return w.permute(0,5,1,6,2,4,8,7,3,9).contiguous().view(MB,64,16384).view(torch.uint8)
def encode_b13(w,src=None):
	r=encode_bf16(w,src).view(-1,4,4,128,2,4,2).long()
	e,C,ar=r[...,1]&127,r.shape[0],lambda n:torch.arange(n,device=r.device)
	def tile(value,reducer):
		wa=value.reshape(C,4,4,4,32,2,4)
		v=reducer(wa,(2,4,5,6),keepdim=True)
		return v.expand(C,4,1,4,32,1,1).reshape(C,4,1,128,1,1)
	hi=tile(e,torch.amax)
	out=torch.where(e<hi-14,e,-1)
	E=tile(out,torch.amax)
	x14= (E>=0)& (E!=tile(torch.where(out<0,127,out),torch.amin))
	b=torch.where(x14,tile(torch.where(e>0,e,127),torch.amin)-1,(hi-15).clamp(min=0))
	E=torch.where(x14,0,E.clamp(min=0))
	d=torch.where(e>b,e-b,0)
	if int(d.max())>31: raise ValueError("BF16 tile outside the 14-bit window")
	ba= (hi-7).clamp(min=0)
	ou=torch.where(e<=ba,e,-1)
	es=tile(ou,torch.amax)
	fi= (es<0)| (es==tile(torch.where(ou<0,127,ou),torch.amin))
	b=torch.where(fi,ba,b)
	E=torch.where(fi,es.clamp(min=0),E)
	d=torch.where(e>b,e-b,0)
	mie=tile(e,torch.amin)
	af=hi-mie<=7
	d=torch.where(af,e-mie,d)
	E=torch.where(af,mie,E)
	b=torch.where(af,mie,b)
	sh= (8*ar(4)+7-2*ar(4).view(4,1,1)-ar(2).view(2,1)).view(4,1,2,4)
	pls= [((d>>bit&1)<<sh).sum((2,4,5)).int().reshape(C,4,4,32) for bit in (3,4)]
	fl=tile(d,torch.amax)[:,:,0,::32,0,0]
	h0,h1=fl>=8,fl>=16
	ne=h0.int()+h1.int()
	cs=ne.reshape(-1).cumsum(0)
	npl=int(cs[-1])
	sl=torch.cat((cs.new_zeros(1),cs[:-1])).reshape_as(ne).int()
	hd= (b-E|E<<8)[:,:,0,::32,0,0].int()|h1.int()<<7|h0.int()<<15|torch.where(h0,sl,0)<<16
	ni=d&7|r[...,1]>>7<<3
	pairs=ni[...,0,:]|ni[...,1,:]<<4
	hdr=torch.cat((hd.contiguous().view(torch.uint8).reshape(C,4,16),r.new_zeros((C,4,16),dtype=torch.uint8)),2)
	pa=torch.cat([a.to(torch.uint8).reshape(C,4,-1) for a in (r[...,0],pairs)]+ [hdr],2).reshape(C,24704)
	out=pa.new_zeros((C+C//256,24704))
	out[:C]=pa
	if npl:
		pb=out[C:].view(torch.int32).reshape(-1,32)
		assert npl<=pb.shape[0],f"b13 plane overflow {npl} > {pb.shape[0]}"
		pb[sl[h0]]=pls[0][h0]
		if h1.any():pb[sl[h1]+1]=pls[1][h1]
	return out
def w13_rows(device):
	r=torch.arange(2*D,device=device)
	mb,T,wq,hi,g=r//256,r%256//64,r%64//16,r%16//8,r%8
	return 128*mb+32*T+8*wq+g+D*hi
@torch.no_grad()
def encode_experts(w,scale,out,src=None):
	for e in range(w.shape[0]): out[e]=encode_rows(w[e],scale[e],src)
	return out
def shift_input(experts,norm):
	gs=getattr(experts,"r6e_gs13",None)
	if gs is None or norm is None: return
	norm.precompute_effective_weight()
	norm._get_effective_weight().mul_(2.0**-X_SHIFT)
	gs.mul_(2.0**X_SHIFT)
def global_scales(gate_up_scale_2,down_scale_2):
	gs13=gate_up_scale_2.reshape(gate_up_scale_2.shape[0],-1)[:,0].float()*GS_FIX
	gs2=down_scale_2.reshape(-1).float()*GS_FIX
	return gs13.contiguous(),gs2.contiguous()
COST= [653,572,505,425,697,604,528,617,1059,662,582,522,428,729,583,496,662,919,1000]
ROUTE_STORE_MIN_ROWS=128
_route_store=None
route_store_armed=False
shard_rpos=None
class RouteStore:
	def __init__(self,group,max_rows):
		import torch.distributed._symmetric_memory as symm_mem
		dev=torch.device("cuda",torch.cuda.current_device())
		self.world,self.rank=group.size(),group.rank()
		self.max_rows=max_rows
		self.slots=symm_mem.empty((max_rows*TOPK+1,D),dtype=torch.bfloat16,device=dev)
		self.slots[max_rows*TOPK].zero_()
		self.handle=symm_mem.rendezvous(self.slots,group)
		self.peer=torch.tensor([int(p) for p in self.handle.buffer_ptrs],dtype=torch.int64,device=dev)
		ctl,self.poff=self.slots[max_rows*TOPK].view(torch.int32),max_rows*TOPK*D*2
		self.paces,self.bar_arr,self.bar_peers=ctl[:2*self.world],ctl[16:16+self.world],self.peer+ (max_rows*TOPK*D*2+64)
		self.ep_arr=ctl[32:32+self.world]
		self.cta_st=torch.zeros((4,),dtype=torch.int32,device=dev)
		self.rpos=torch.arange(max_rows*TOPK,dtype=torch.int32,device=dev)
		self.pace=torch.zeros((4,),dtype=torch.int64,device=dev)
		self.pace_row=torch.zeros((16,),dtype=torch.int32,device=dev)
		self.handle.barrier(channel=0)
def route_store_for(num_tokens):
	st=_route_store
	if st is None or not route_store_armed or num_tokens%st.world: return None
	return st if ROUTE_STORE_MIN_ROWS<=num_tokens//st.world<=st.max_rows else None
def sp_partial_out(x):
	st=None if get_forward().sp_active else getattr(get_parallel().tp_group.ca_comm,"mc_staging",lambda *_: None)(x.shape,x.dtype)
	return torch.empty_like(x) if st is None else st
_ls= {}
_postw= {}
def take_routes(owner,topk_ids):
	pl,owner._planned=getattr(owner,"_planned",None),None
	if pl is None or pl[0] is not topk_ids: return None
	ma=torch.cuda.current_stream()
	ma.wait_stream(pl[2])
	if not _capturing(): pl[1][0].record_stream(ma)
	return pl[1]
def norm_supported(experts):
	return experts._post_expert_norm_weight_first and abs(experts._post_expert_norm_eps-POST_EPS)<1e-12
def _capturing():
	return torch.cuda.is_current_stream_capturing()
@functools.cache
def _num_sms(dev):
	return torch.cuda.get_device_properties(dev.index).multi_processor_count
def _local_start(ls,dev):
	key=dev.index,int(ls)
	t=_ls.get(key)
	if t is None:
		t=torch.full((1,),int(ls),dtype=torch.int32,device=dev)
		if not _capturing(): _ls[key]=t
	return t
def _post_weight(post_w):
	if post_w.dtype==torch.float32: return post_w.contiguous()
	key=post_w.data_ptr(),post_w._version
	hit=_postw.get(key)
	if hit is not None and hit[0] is post_w: return hit[1]
	f=post_w.float().contiguous()
	if not _capturing(): _postw[key]=post_w,f
	return f
def route_r6(topk_ids,local_start,nloc,remap=None,rep=None,split=None,ext=None):
	ext=ext or build()
	dev=topk_ids.device
	G=_num_sms(dev)
	n=topk_ids.shape[0]*TOPK
	rp=n+nloc*64
	np= (rp+255)//256+2*nloc
	st=route_store_for(topk_ids.shape[0])
	mp=3 if st is not None and rp>196608 else 1
	ca= ((rp+mp-1)//mp+63)//64*64+256 if mp>1 else rp
	sizes= (rp,n,4*np,mp*4*(G+1),mp*(2*G+64)+32)+ ((rp,) if st else ())
	offs,o= [],0
	for s in sizes:
		offs.append(o)
		o+= (s+63)//64*64
	ws=torch.empty((o,),dtype=torch.int32,device=dev)
	li=tuple(ws[a:a+s] for a,s in zip(offs,sizes))
	rkt,sh,e=li[5] if st else ws[:0],topk_ids.shape[0]//st.world if st else 0,ws[:0]
	ic=topk_ids.to(torch.int32).contiguous()
	if isinstance(split,tuple):
		acc,pa,lo,me=split
		ext.route(ic,_local_start(local_start,dev),*li[:5],G,COST,nloc,e if remap is None else remap,e if rep is None else rep,e,rkt,sh,acc,SPLIT_WHOLE,SPLIT_PART,pa,e if lo is None else lo,me,ca if mp>1 else 0,mp)
	else:
		ext.route(ic,_local_start(local_start,dev),*li[:5],G,COST,nloc,e if remap is None else remap,e if rep is None else rep,e if split is None else split,rkt,sh,e,0,0,e,e,0,ca if mp>1 else 0,mp)
	return ws,li,G,ca
def moe_r6(x,topk_ids,topk_scores,w13,w2,gs13,gs2,post_w,local_start,out,routes=None,ext=None,rep=()):
	T=x.shape[0]
	if T==0: return out
	ext=ext or build()
	dev=x.device
	routes=routes or route_r6(topk_ids,local_start,w13.shape[0],ext=ext)
	_,li,G,rp=routes
	ro,rpos,pi,seg,fl=li[:5]
	rk=li[5] if len(li)>5 else None
	buf=torch.empty((1 if rk is not None else 2,rp,D),dtype=torch.bfloat16,device=dev)
	in2,y=buf[0],buf[-1]
	pa=torch.empty((G,128*256),dtype=torch.float32,device=dev)
	no=pa[:0]
	r13,r2=rep or (no,no)
	sp_early_gather_join()
	st=_route_store
	if rk is not None: ext.pace(st.pace,st.pace_row,False,no,0,0)
	xc=x.contiguous()
	if rk is None:
		ext.gemm(0,w13,gs13,xc,ro,pi,seg,pa,fl,in2,no,G,no,r13)
		ext.gemm(1,w2,gs2,in2,ro,pi,seg,pa,fl,y,no,G,no,r2)
		ext.combine(y,rpos,topk_scores.float().contiguous(),_post_weight(post_w),out)
		return out
	ext.gemm_mp(w13,gs13,w2,gs2,xc,ro,pi,seg,pa,fl,in2,rk,G,st.peer,r13,r2,seg.numel()//(4*(G+1)))
	ext.pace(st.pace,st.pace_row,True,st.peer,st.poff,st.rank)
	S=T//st.world
	out=out[:S]
	sc=topk_scores if topk_scores.shape[0]==S else topk_scores[st.rank*S: (st.rank+1)*S]
	ext.combine(st.slots[:S*TOPK],st.rpos[:S*TOPK] if shard_rpos is None else shard_rpos,sc.float().contiguous(),_post_weight(post_w),out,st.ep_arr,st.pace)
	return out
SPLIT_WHOLE=1024
SPLIT_PART=64
def eplb_split(topk_ids,acc,me=0):
	if topk_ids.numel()==0: return None
	st=route_store_for(topk_ids.shape[0])
	pa=st.paces if st is not None else topk_ids[:0]
	return acc,pa,None if st is None else st.pace,me
