import torch
import torch.distributed as dist
import triton
import triton.language as tl
from sglang.kernels.ops.communication.all_reduce import IPCManager


@triton.jit
def _gather(ids,shards,ranges,output,n_tokens,first_row,fill,H:tl.constexpr,RANKS:tl.constexpr,BLOCK:tl.constexpr,BLK:tl.constexpr):
	row,col=tl.program_id(0),tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
	if BLK>1 and row%BLK:
		tl.store(output+row*H+col,tl.load(fill+col,mask=col<H,other=0.),mask=col<H)
		return
	idx=row//BLK if BLK>1 else first_row+row
	token=tl.load(ids+idx,mask=idx<n_tokens,other=-1)
	rank=tl.arange(0,RANKS)
	limits=ranges+5*rank
	original_start=tl.load(limits)
	original= (original_start<=token)& (token<tl.load(limits+1))
	added_start=tl.load(limits+2)
	added= (added_start<=token)& (token<tl.load(limits+3))
	owner=tl.max(tl.where(original|added,rank,-1),axis=0)
	local_id=tl.sum(tl.where(original,token-original_start,tl.where(added,token-added_start+tl.load(limits+4),0)),axis=0)
	source=tl.load(shards+tl.maximum(owner,0)).to(tl.pointer_type(tl.bfloat16))
	val=tl.load(source+local_id.to(tl.int64)*H+col,mask=(owner>=0)& (col<H),other=0.)
	tl.store(output+row*H+col,tl.where(val==0,0.,val),mask=col<H)


class PeerEmbedding:
	def __init__(self,weight,bounds,group,rank,world):
		self.manager=IPCManager()
		self.weight=weight
		handles=self.manager.batch_get_handles([weight.data_ptr()])
		lo= [(list(handle),int(offset)) for handle,offset in handles],bounds
		gathered= [None]*world
		dist.all_gather_object(gathered,lo,group=group)
		pt= [weight.data_ptr() if i==rank else self.manager.batch_open_handles(handle)[0] for i,(handle,_) in enumerate(gathered)]
		self.ptrs=torch.tensor(pt,device=weight.device,dtype=torch.uint64)
		self.bounds=torch.tensor([v for _,v in gathered],device=weight.device,dtype=torch.int64)
		self.rank,self.world,self.h,self._fid=rank,world,weight.shape[1],None

	def _run(self,g,ids,out,n,fr,fill,blk):
		bl=min(2048,triton.next_power_of_2(self.h))
		_gather[g,triton.cdiv(self.h,bl)](ids,self.ptrs,self.bounds,out,n,fr,fill,H=self.h,RANKS=self.world,BLOCK=bl,BLK=blk)
	def __call__(self,ids):
		ro=triton.cdiv(ids.numel(),self.world)
		re=self.weight.new_empty((ro,self.h))
		self._run(ro,ids,re,ids.numel(),self.rank*ro,re,1)
		return re
	def block(self,ids,fid,bsz,norm=None):
		if self._fid!=fid:
			r=self.weight.new_empty((1,self.h))
			self._run(1,torch.tensor([fid],device=self.weight.device,dtype=torch.int64),r,1,0,r,1)
			self._fid,self._frow=fid,r[0]
		if ids is None: return
		bs=ids.numel()
		out=self.weight.new_empty((bs,bsz,self.h))
		if bs: self._run(bs*bsz,ids.contiguous().view(-1),out,bs,0,self._frow,bsz)
		return norm(out) if norm else out


def prepare_peer_embedding(embed,group,attr="_sp_peer_embedding",mask_id=None):
	src=embed._embedding if hasattr(embed,"_embedding") and hasattr(embed,"_norm") else embed
	try:
		we,sh,tp,od=src.weight,src.shard_indices,src.tp_size,src.output_dtype
	except AttributeError:
		return
	co,w=getattr(group,"ca_comm",None),group.world_size
	if co is None or co.disabled or sh is None or w!=tp or not we.is_cuda or we.dtype!=torch.bfloat16 or od not in (None,we.dtype) or not we.is_contiguous() or w&w-1:
		return
	bo=sh.org_vocab_start_index,sh.org_vocab_end_index,sh.added_vocab_start_index,sh.added_vocab_end_index,sh.num_org_elements_padded
	pe=getattr(src,"_sp_peer_embedding",None) or getattr(embed,attr,None) or PeerEmbedding(we.detach(),bo,group.cpu_group,group.rank_in_group,w)
	if mask_id is not None: pe.block(None,int(mask_id),1)
	setattr(embed,attr,pe)
