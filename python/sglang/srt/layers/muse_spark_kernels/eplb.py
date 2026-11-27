import numpy as np
import torch
from sglang.srt.distributed import get_moe_ep_group
NLOC=32
RANKS=8
EXPERTS=NLOC*RANKS
REPLICAS=4
BF16_REPLICAS=4
MIN_TOKENS=1024
FIRST_REFIT_TOKENS=1<<18
class Slots:
	def __init__(self,a,b):
		self.a,self.b,self.shape,self.device=a,b,(len(a)+len(b),*a.shape[1:]),a.device
	def __getitem__(self,i):
		return self.a[i] if i<len(self.a) else self.b[i-len(self.a)]
def layout_tensors(w13,w2,gs13,gs2):
	sl,dev=w13.shape[0],w13.device
	e=torch.arange(EXPERTS,dtype=torch.int32,device=dev)
	pad=torch.zeros((sl-NLOC,),dtype=gs13.dtype,device=dev)
	return {
		"r6e_w13":w13,"r6e_w2":w2,"r6e_gs13":torch.cat([gs13,pad]),"r6e_gs2":torch.cat([gs2,pad]),
		"r6e_prim":e//NLOC*sl+e%NLOC,"r6e_rep":torch.full((EXPERTS,),-1,dtype=torch.int32,device=dev),
		"r6e_load":torch.zeros((EXPERTS,),dtype=torch.int64,device=dev)}
def place(counts,replicas):
	ranked= [int(e) for e in np.lexsort((np.arange(EXPERTS),-np.asarray(counts,dtype=np.float64)))]
	rep= {}
	for j in range(replicas):
		for r in range(RANKS):
			q= (r+1+j% (RANKS-1))%RANKS
			rep[next(e for e in ranked if e//NLOC==q and e not in rep)]=r
	return rep
def plan(old,new,replicas):
	ass= {e:rj for e,rj in old.items() if new.get(e)==rj[0]}
	used=set(ass.values())
	fr= {r: [j for j in range(replicas) if (r,j) not in used] for r in range(RANKS)}
	mo= []
	for e in sorted(new):
		if e not in ass:
			rj=new[e],fr[new[e]].pop(0)
			ass[e]=rj
			mo.append((e,)+rj)
	return ass,mo
def rep_table(assign,slots):
	rep=torch.full((EXPERTS,),-1,dtype=torch.int32)
	for e,(r,j) in assign.items(): rep[e]=slots*r+NLOC+j
	return rep
class _ModelState:
	def __init__(self,layers):
		self.layers=layers
		self.assign= [{} for _ in layers]
		self.tokens=0
		self.refits=0
		self.gs=None
		self.buf=None
_models= {}
def _state(model):
	st=_models.get(id(model))
	if st is None:
		la= [m for m in model.modules() if isinstance(getattr(m,"r6e_load",None),torch.Tensor)]
		st=_models[id(model)]=_ModelState(la)
		for ke in la: ke.r6e_load.zero_()
	return st
def on_forward_end(model,forward_batch):
	st=_state(model)
	ids=getattr(forward_batch,"input_ids",None)
	if st.refits or not st.layers or ids is None or ids.shape[0]<MIN_TOKENS: return
	st.tokens+=ids.shape[0]
	if st.tokens>=FIRST_REFIT_TOKENS:
		lo=torch.stack([ke.r6e_load for ke in st.layers])
		_bcast(get_moe_ep_group(),lo,0)
		refit(st,lo)
def add_bf16_slots(model):
	for m in model.modules():
		if getattr(m,"_r6",None): m.add_replica_slots(BF16_REPLICAS)
def warm_up(model):
	if any("r6e_load" in getattr(getattr(m,"kernel_experts",None),"tensor_names",()) for m in model.modules()):
		_bcast(get_moe_ep_group(),torch.zeros(1,device=torch.cuda.current_device()),0)
def _bcast(group,t,src):
	co=getattr(group,"pynccl_comm",None)
	if not getattr(co,"available",False):
		torch.distributed.broadcast(t,src=group.ranks[src],group=group.device_group)
	else:
		with co.change_state(enable=True):
			co.broadcast(t,src)
@torch.no_grad()
def refit(st,load):
	group=get_moe_ep_group()
	me=group.rank_in_group
	layers=st.layers
	counts=load.cpu().numpy()
	plans= [plan(st.assign[i],place(counts[i],n),n) for i,n in enumerate(ke.r6e_w13.shape[0]-NLOC for ke in layers)]
	if st.gs is None:
		gs=torch.stack([torch.stack([ke.r6e_gs13[:NLOC],ke.r6e_gs2[:NLOC]]) for ke in layers])
		st.gs= [gs if r==me else torch.empty_like(gs) for r in range(RANKS)]
		for r in range(RANKS): _bcast(group,st.gs[r],r)
		st.buf=torch.empty_like(max((ke.r6e_w13[0] for ke in layers),key=torch.numel)).view(-1)
	for ke,(_,moves) in zip(layers,plans):
		for e,r,j in moves:
			o=e//NLOC
			for w in (ke.r6e_w13,ke.r6e_w2):
				x=w[e%NLOC] if o==me else w[NLOC+j] if r==me else st.buf[:w[0].numel()].view(w[0].shape)
				_bcast(group,x,o)
	for i,(ke,(assign,_)) in enumerate(zip(layers,plans)):
		ke.r6e_rep.copy_(rep_table(assign,ke.r6e_w13.shape[0]))
		for e,(r,j) in assign.items():
			if r==me:
				ke.r6e_gs13[NLOC+j]=st.gs[e//NLOC][i,0,e%NLOC]
				ke.r6e_gs2[NLOC+j]=st.gs[e//NLOC][i,1,e%NLOC]
		st.assign[i]=assign
	torch.cuda.current_stream().synchronize()
	st.refits,st.buf=st.refits+1,None
