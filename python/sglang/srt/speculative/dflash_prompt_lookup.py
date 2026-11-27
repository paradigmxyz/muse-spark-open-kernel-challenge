from array import array
import hashlib
import logging
import re
import weakref
import numpy as np
import torch
from sglang.srt.function_call.muse_glimmer_format import EOM,EOT,MESSAGE,START
from sglang.srt.utils.common import flatten_arrays_to_int64_tensor
import triton
import triton.language as tl
logger=logging.getLogger(__name__)
_SCORE_BLOCK=512
_MIN_MATCH,_MAX_MATCH=5,64
MAX_VERIFY_ENTRIES=36
COPY_WIDTH=64
_NEVER=tl.constexpr(_MAX_MATCH+1)
_TIER,_AGREE=tl.constexpr(1<<30),tl.constexpr(2)
@triton.jit
def _prompt_lookup_score_kernel(hist_ptr,rows_ptr,seq_lens_ptr,part_ptr,last_ptr,draft_ptr,hist_stride,draft_stride,max_len,n_blocks,MIN_MATCH:tl.constexpr,MAX_MATCH:tl.constexpr,BLOCK:tl.constexpr,K:tl.constexpr):
	b=tl.program_id(0)
	blk=tl.program_id(1)
	L=tl.minimum(tl.load(seq_lens_ptr+b).to(tl.int64)+1,max_len)
	if blk*BLOCK>=L:
		tl.store(part_ptr+b*n_blocks+blk,-1)
		return
	row=tl.load(rows_ptr+b).to(tl.int64)
	hrow=hist_ptr+row*hist_stride
	tier=tl.where(tl.load(last_ptr+row)==0,0,_TIER)
	p=blk*BLOCK+tl.arange(0,BLOCK)
	alive= (p>=1)& (p<L)
	run=tl.zeros([BLOCK],dtype=tl.int32)
	tl.static_assert(MAX_MATCH%4==0)
	d=0
	live=tl.max(alive.to(tl.int32),axis=0)
	while (live>0)& (d<MAX_MATCH):
		for j in tl.static_range(4):
			tpos=L-1- (d+j)
			t=tl.load(hrow+tl.maximum(tpos,0))
			q=p-1- (d+j)
			h=tl.load(hrow+q,mask=(q>=0)& (p<L),other=-1)
			alive=alive& (q>=0)& (tpos>=0)& (h==t)
			run+=alive.to(tl.int32)
		d+=4
		live=tl.max(alive.to(tl.int32),axis=0)
	agree=tl.zeros([BLOCK],dtype=tl.int32)
	same= (p>=1)& (p<L)
	for j in tl.static_range(K):
		tok=tl.load(hrow+p+j%tl.maximum(L-p,1),mask=same)
		same&=tok==tl.load(draft_ptr+b*draft_stride+1+j)
		agree+=same.to(tl.int32)
	whole=agree==K
	score=tl.where((run>=2)|whole,tl.where((run>=MIN_MATCH)|whole,tier,0)+ (agree*(MAX_MATCH+1)+run)*max_len+p,-1)
	tl.store(part_ptr+b*n_blocks+blk,tl.max(score,axis=0))
@triton.jit
def _prompt_lookup_merge_kernel(
	hist_ptr,rows_ptr,seq_lens_ptr,part_ptr,last_ptr,draft_ptr,wide_ptr,fired_ptr,hist_stride,draft_stride,
	max_len,n_blocks,run_ptr,K:tl.constexpr,K_P2:tl.constexpr,NB_P2:tl.constexpr,WIDE:tl.constexpr):
	b=tl.program_id(0)
	row=tl.load(rows_ptr+b).to(tl.int64)
	L=tl.minimum(tl.load(seq_lens_ptr+b).to(tl.int64)+1,max_len)
	blks=tl.arange(0,NB_P2)
	part=tl.load(part_ptr+b*n_blocks+blks,mask=blks<n_blocks,other=-1)
	best=tl.max(part,axis=0)
	sc=tl.maximum(best,0)%_TIER
	p= (sc%max_len).to(tl.int64)
	period=tl.maximum(L-p,1)
	last=tl.load(last_ptr+row)
	need=tl.where(last>K,7,tl.where((last==2)| (last==3),5,6))
	run=sc//max_len%_NEVER
	fire= (best>=0)&tl.where(last==0,sc//max_len>=_NEVER,(run>=need)| (sc//max_len//_NEVER>=_AGREE))
	tl.store(fired_ptr+b,fire.to(tl.int32))
	col=tl.arange(0,K_P2)
	use=fire& (col<K)
	tok=tl.load(hist_ptr+row*hist_stride+p+col%period,mask=use,other=0)
	tl.store(draft_ptr+b*draft_stride+1+col,tok.to(draft_ptr.dtype.element_ty),mask=use)
	if WIDE>K+1:
		wc=tl.arange(0,WIDE)
		wt=tl.load(hist_ptr+row*hist_stride+p+ (wc-1)%period,mask=fire& (wc>0),other=0)
		tl.store(wide_ptr+b*WIDE+wc,wt.to(wide_ptr.dtype.element_ty),mask=wc>0)
		tl.store(run_ptr+b,tl.where(fire& ((last>K)| (run>K)| (sc//max_len>=K*_NEVER)),run+1,0))
@triton.jit(do_not_specialize=["nblk_ptr","slot_ptr","par_ptr","offs_ptr","run_ptr","end_ptr","seq_lens_ptr","order_ptr","read_ptr","bs","v"])
def _copy_assign_kernel(nblk_ptr,slot_ptr,par_ptr,offs_ptr,run_ptr,end_ptr,seq_lens_ptr,order_ptr,read_ptr,bs,v,N:tl.constexpr,LOG_N:tl.constexpr,BLK:tl.constexpr,BS_P2:tl.constexpr,V_P2:tl.constexpr):
	i=tl.arange(0,BS_P2)
	ok=i<bs
	run=tl.load(run_ptr+i,mask=ok,other=0)
	left=tl.load(end_ptr+i,mask=ok,other=0)-tl.load(seq_lens_ptr+i,mask=ok,other=0)
	lim=tl.where(run>0,tl.minimum(tl.maximum(left//BLK,1),N),1)
	first= (run[None,:]>run[:,None])| (run[None,:]==run[:,None])& (i[None,:]<i[:,None])
	cur=tl.full([BS_P2],1,tl.int64)
	pool=v
	for r in tl.static_range(LOG_N):
		grow=tl.where(ok,tl.maximum(tl.minimum(2<<r,lim)-cur,0),0)
		give=tl.minimum(grow,tl.maximum(pool-tl.sum(tl.where(first,grow[None,:],0),1),0))
		cur+=give
		pool-=tl.sum(give,0)
	nb=tl.minimum(tl.load(nblk_ptr+i,mask=ok,other=1),cur)
	need=cur-nb
	before=tl.sum(tl.where(first,need[None,:],0),1)
	e=tl.arange(0,V_P2)
	eok=e<v
	par=tl.load(par_ptr+e,mask=eok,other=0)
	offs=tl.load(offs_ptr+e,mask=eok,other=0)
	dead=eok& (offs>=_gather(nb,par,i)*BLK)
	rank=tl.cumsum(dead.to(tl.int32),0)-dead.to(tl.int32)
	hit=dead[:,None]& (rank[:,None]>=before[None,:])& (rank[:,None]< (before+need)[None,:])
	to=tl.sum(tl.where(hit,i[None,:],0),1)
	moved=tl.max(hit.to(tl.int32),1)>0
	j=_gather(nb,to,i)+rank-_gather(before,to,i)
	tl.store(slot_ptr+par*N+offs//BLK,-1,mask=moved)
	tl.store(par_ptr+e,to,mask=moved)
	tl.store(offs_ptr+e,j*BLK,mask=moved)
	tl.store(nblk_ptr+i,nb+tl.minimum(need,tl.maximum(tl.sum(dead.to(tl.int32),0)-before,0)),mask=ok)
	live=eok& (moved|~dead)
	stop=dead&~moved
	n_live=tl.sum(live.to(tl.int32),0)
	row=tl.where(live,tl.cumsum(live.to(tl.int32),0),n_live+tl.cumsum(stop.to(tl.int32),0))-1
	tl.store(slot_ptr+tl.where(moved,to,par)*N+tl.where(moved,j,offs//BLK),tl.where(live,bs+row,-1),mask=eok)
	tl.store(order_ptr+row,e,mask=eok)
	tl.store(read_ptr,(bs+n_live)*BLK)
@triton.jit(do_not_specialize=["K"])
def _prompt_lookup_append_kernel(hist_ptr,rows_ptr,starts_ptr,tokens_ptr,counts_ptr,last_ptr,hist_stride,max_len,SHIFT:tl.constexpr,HAS_COUNTS:tl.constexpr,K,K_P2:tl.constexpr):
	b=tl.program_id(0)
	row=tl.load(rows_ptr+b).to(tl.int64)
	pos=tl.load(starts_ptr+b).to(tl.int64)+SHIFT+tl.arange(0,K_P2)
	col=tl.arange(0,K_P2)
	keep= (col<K)& (pos>=0)& (pos<max_len)
	if HAS_COUNTS:
		n=tl.load(counts_ptr+b)
		keep=keep& (col<n)
		tl.store(last_ptr+row,n)
	else:
		tl.store(last_ptr+row,0)
	tok=tl.load(tokens_ptr+b*K+col,mask=keep)
	tl.store(hist_ptr+row*hist_stride+pos,tok.to(tl.int32),mask=keep)
@triton.jit
def _chain_accept_kernel(cand_ptr,pred_ptr,nblk_ptr,slot_ptr,prefix_ptr,accept_ptr,commit_ptr,bonus_ptr,out_ptr,ent_ptr,lens_ptr,N:tl.constexpr,BLK:tl.constexpr,L_P2:tl.constexpr,N_P2:tl.constexpr):
	b=tl.program_id(0)
	L:tl.constexpr=N*BLK
	j=tl.arange(0,L_P2)
	s=tl.maximum(tl.load(slot_ptr+b*N+ (j+1)//BLK,mask=j+1<L,other=0),0)
	nxt=tl.load(cand_ptr+s*BLK+ (j+1)%BLK,mask=j+1<L,other=0)
	s=tl.maximum(tl.load(slot_ptr+b*N+j//BLK,mask=j<L,other=0),0)
	pred=tl.load(pred_ptr+s*BLK+j%BLK,mask=j<L,other=0)
	hit= (nxt==pred)& (j<tl.load(nblk_ptr+b)*BLK-1)
	acc=tl.min(tl.where(hit,L_P2,j),axis=0)
	bonus=tl.sum(tl.where(j==acc,pred,0),axis=0)
	tl.store(out_ptr+b*L+j,tl.where((j==acc)| (j==L-1),bonus,nxt),mask=j<L)
	tl.store(accept_ptr+b,acc)
	tl.store(commit_ptr+b,acc+1)
	tl.store(bonus_ptr+b,bonus)
	tl.store(lens_ptr+b,tl.load(prefix_ptr+b)+acc+1)
	k=tl.arange(0,N_P2)
	e=tl.load(slot_ptr+b*N+k,mask=k<N,other=-1)
	tl.store(ent_ptr+e,tl.minimum(tl.maximum(acc+1-k*BLK,0),BLK),mask=e>=0)
@triton.jit
def _verify_rows_kernel(tok_ptr,loc_ptr,pos_ptr,rpi_ptr,pre_ptr,copy_ptr,par_ptr,offs_ptr,nblk_ptr,order_ptr,r2t_ptr,ids_ptr,vloc_ptr,vpos_ptr,vrpi_ptr,vpre_ptr,bs,r2t_stride,width,BLK:tl.constexpr):
	e=tl.program_id(0)
	c=tl.arange(0,BLK)
	if e<bs:
		tl.store(ids_ptr+e*BLK+c,tl.load(tok_ptr+e*BLK+c))
		tl.store(vloc_ptr+e*BLK+c,tl.load(loc_ptr+e*BLK+c))
		tl.store(vpos_ptr+e*BLK+c,tl.load(pos_ptr+e*BLK+c))
		tl.store(vrpi_ptr+e,tl.load(rpi_ptr+e))
		tl.store(vpre_ptr+e,tl.load(pre_ptr+e))
	else:
		k=tl.load(order_ptr+e-bs)
		i=tl.load(par_ptr+k)
		o=tl.load(offs_ptr+k)
		row=tl.load(rpi_ptr+i)
		pre=tl.load(pre_ptr+i)+o
		tl.store(ids_ptr+e*BLK+c,tl.load(copy_ptr+i*width+o+c))
		loc=tl.load(r2t_ptr+row*r2t_stride+pre+c)
		tl.store(vloc_ptr+e*BLK+c,loc.to(vloc_ptr.dtype.element_ty))
		tl.store(vpos_ptr+e*BLK+c,(pre+c).to(vpos_ptr.dtype.element_ty))
		tl.store(vrpi_ptr+e,row)
		tl.store(vpre_ptr+e,tl.where(o>=tl.load(nblk_ptr+i)*BLK,0,pre))
def chain_accept(cand,pred,nblk,slot,prefix_lens):
	bs,n=slot.shape
	blk=cand.shape[1]
	acc,co=torch.empty((2,bs),dtype=torch.int32,device=cand.device)
	bo,out=torch.empty(bs,dtype=pred.dtype,device=cand.device),torch.empty((bs,n*blk),dtype=cand.dtype,device=cand.device)
	ent,le=torch.zeros(cand.shape[0],dtype=torch.int32,device=cand.device),torch.empty_like(prefix_lens)
	_chain_accept_kernel[(bs,)](cand.contiguous(),pred.contiguous(),nblk,slot.contiguous(),prefix_lens,acc,co,bo,out,ent,le,N=n,BLK=blk,L_P2=triton.next_power_of_2(n*blk),N_P2=triton.next_power_of_2(n))
	return acc,co,bo,out,ent,le
class CopyEntries:
	def __init__(self,ent,bs,width,block,device,dtype,ends):
		n,v=width//block,len(ent)
		slot= [[i]+[-1]*(n-1) for i in range(bs)]
		for e,(i,j) in enumerate(ent): slot[i][j]=bs+e
		self.par_cpu= [i for i,_ in ent]
		ho= [n-r.count(-1) for r in slot]+ [x for r in slot for x in r]+self.par_cpu+ [j*block for _,j in ent]
		ho+=list(range(v))+ [(bs+v)*block]+ends
		dev=torch.tensor(ho,dtype=torch.int64).to(device,non_blocking=True)
		self.nblk,self.slot,self.par,self.offs,self.order,self.read_rows,self.end=dev.split([bs,bs*n,v,v,v,1,bs])
		self.slot=self.slot.view(bs,n)
		self.run=torch.empty((bs,),dtype=torch.int64,device=device)
		self.tokens=torch.zeros((bs,width),dtype=dtype,device=device)
	def verify_rows(self,draft_tokens,loc_2d,positions_2d,rpi,prefix_lens,req_to_token):
		bs,blk=draft_tokens.shape
		n=bs+len(self.par_cpu)
		ids,loc,pos= (torch.empty((n,blk),dtype=t.dtype,device=t.device) for t in (draft_tokens,loc_2d,positions_2d))
		vr,vp=torch.empty(n,dtype=rpi.dtype,device=rpi.device),torch.empty(n,dtype=prefix_lens.dtype,device=rpi.device)
		_verify_rows_kernel[(n,)](draft_tokens,loc_2d,positions_2d,rpi,prefix_lens,self.tokens,self.par,self.offs,self.nblk,self.order,req_to_token,ids,loc,pos,vr,vp,bs,req_to_token.stride(0),self.tokens.shape[1],BLK=blk)
		return ids,loc,pos,vr,vp
class ChatReplies:
	_TOOL=re.compile(r"<\|start\|>assistant to=(?!(?:self|user|commentary)<)[^\s<]+<\|message\|>")
	_SEAM=re.compile(r"[.!?](?=[A-Z])")
	_OWN=re.compile(r"\A(?! to=(?!(?:self|user|commentary)<)[^\s<]+<\|message\|>)")
	_REASON=re.compile(r"(?<=<\|eo[mt]\|>)\n(?!<\|start\|>)")
	def __init__(self,tokenizer):
		self.tok,self.cache,vo=tokenizer,{},getattr(tokenizer,"get_vocab",dict)()
		self.header,self.ends=None,(-1,-1)
		if not {START,EOM,EOT}<=vo.keys(): return
		self.start,self.eom,self.ends=vo[START],vo[EOM],(vo[EOM],vo[EOT])
		self.vocab_size=max(vo.values())+1
		enc = lambda text:np.array(tokenizer.encode(text,add_special_tokens=False),np.int64)
		self.header,self.own=enc(START+"assistant to=user"+MESSAGE),enc(START+"assistant to=self"+MESSAGE)
	def _reply(self,body):
		if body.size and (body.min()<0 or body.max()>=self.vocab_size): return np.concatenate([self.own[2:],body])
		key=hashlib.blake2b(body,digest_size=16).digest()
		if key not in self.cache:
			if len(self.cache)>=1<<14: self.cache.clear()
			te=self.tok.decode(body.tolist(),clean_up_tokenization_spaces=False).replace("< |","<|")
			te=self._OWN.sub(" to=self"+MESSAGE,self._REASON.sub(START+"assistant to=self"+MESSAGE,te),1)
			pos,pa=0,[]
			for tool in self._TOOL.finditer(te):
				se=None
				for se in self._SEAM.finditer(te,max(pos,te.rfind("|>",0,tool.start())+2),tool.start()): pass
				if se:
					pa+= [te[pos:se.end()],EOM+START+"assistant to=commentary"+MESSAGE]
					pos=se.end()
			ids= []
			for t in self.tok.encode("".join(pa)+te[pos:],add_special_tokens=False):
				if t==self.start and not (ids and ids[-1] in self.ends): ids.append(self.eom)
				ids.append(t)
			self.cache[key]=np.array(ids,np.int64)
		return self.cache[key]
	def history(self,ids,n):
		if self.header is None: return None
		p,k=np.frombuffer(ids,np.int64)[:n],len(self.header)
		at=np.flatnonzero(p[k-1:]==self.header[-1])
		at=at[np.all([p[at+i]==h for i,h in enumerate(self.header)],axis=0)][-16:]
		if not at.size: return None
		en=np.flatnonzero(np.isin(p,self.ends))
		out,pr= [],0
		for a,e in zip(at,np.append(en,n)[np.searchsorted(en,at+k)]):
			out+= [p[pr:a],self.own[:2],self._reply(p[a+k:e])]
			pr=e
		out=np.concatenate(out+ [p[pr:]])[-n:]
		return np.concatenate([np.full(n-len(out),-1,np.int64),out])
class DFlashPromptLookup:
	@classmethod
	def maybe_create(cls,req_to_token_pool,block_size,device,tokenizer):
		return cls(req_to_token_pool.req_to_token.shape,block_size,device,ChatReplies(tokenizer))
	def __init__(self,req_to_token_shape,block_size,device,replies):
		ro,wi=req_to_token_shape
		self.k=block_size-1
		self.copy_width=max(COPY_WIDTH,block_size)
		self.max_len=ml=wi+self.copy_width
		self.n_blocks=triton.cdiv(ml,_SCORE_BLOCK)
		self.hist=torch.zeros((ro,ml),dtype=torch.int32,device=device)
		self._part=torch.empty((ro,self.n_blocks),dtype=torch.int32,device=device)
		self._last=torch.zeros((ro,),dtype=torch.int32,device=device)
		self.fired=torch.zeros((ro,),dtype=torch.int32,device=device)
		self._owner= {}
		self._seen,self._hbytes,self._eot_b= {},{},array('i',[replies.ends[1]]).tobytes()
		self._warned_foreign=False
		self._replies=replies
	def on_extend(self,batch,next_token_ids,num_reqs=None):
		pa,ds= [],[]
		for req in batch.reqs[:num_reqs]:
			row=req.kv.req_pool_idx
			ids=req.full_untruncated_fill_ids
			end=len(ids) if req.extend_end is None else req.extend_end
			end=min(end,len(ids),self.max_len-1)
			ow=self._owner.get(row)
			mi=ow and ow[0]() is req
			st=min(ow[1],end) if mi else 0
			hi=ow[2] if mi else self._replies.history(ids,len(req.origin_input_ids))
			if end>st:
				pa.append(ids[st:end] if hi is None else np.concatenate([hi[st:end],np.frombuffer(ids,np.int64)[max(st,len(hi)):end]]))
				ds.append((row,st,end-st))
			self._owner[row]=weakref.ref(req),end,hi
			self._seen.pop(row,None)
		if pa:
			fl=flatten_arrays_to_int64_tensor(pa,self.hist.device,pin=True)
			off=0
			for row,st,n in ds:
				self.hist[row,st:st+n].copy_(fl[off:off+n])
				off+=n
		ro=batch.req_pool_indices[:num_reqs]
		self._append(ro,batch.seq_lens[:num_reqs],next_token_ids.view(len(ro),-1),None,0)
	def prefetch(self,req):
		row=req.kv.req_pool_idx
		ow=self._owner.get(row)
		if not (ow and ow[0]() is req): self._owner[row]=weakref.ref(req),0,self._replies.history(req.full_untruncated_fill_ids,len(req.origin_input_ids))
	def draft(self,req,k,block):
		row,n=req.kv.req_pool_idx,len(req.origin_input_ids)
		ow=self._owner.get(row)
		if not (ow and ow[0]() is req): ow=self._owner[row]=weakref.ref(req),0,self._replies.history(req.full_untruncated_fill_ids,n)
		t=np.frombuffer(req.full_untruncated_fill_ids,np.int64)[:n] if ow[2] is None else ow[2]
		for lo in (max(n-4096,0),0) if n>3 else ():
			s=t[lo:]
			hit=np.flatnonzero((s[:-3]==t[-3])& (s[1:-2]==t[-2])& (s[2:-1]==t[-1]))
			st=np.flatnonzero(s[:-1]==t[-2])
			pr=st[np.searchsorted(st,hit+1)-1]
			hit=lo+hit[(pr<hit+1)& (s[pr+1]!=t[-1])]
			if hit.size>1 or not lo: break
		if n<4 or not hit.size: return []
		la=t[hit[-1]+3:][:k]
		pr=t[hit[-2]+3:][:len(la)] if hit.size>1 else la[:0]
		ag=np.flatnonzero(np.append(pr!=la[:len(pr)],True))[0]
		return la[: (ag//block+1)*block-1].clip(0).tolist()
	def propose_and_merge(self,batch,seq_lens,draft_tokens,entries=None):
		bs=draft_tokens.shape[0]
		if bs==0 or not self._rows_owned(batch.reqs): return False
		assert draft_tokens.stride(1)==1
		pa=self._part[:bs]
		ro=batch.req_pool_indices
		_prompt_lookup_score_kernel[bs,self.n_blocks](
			self.hist,ro,seq_lens,pa,self._last,draft_tokens,self.hist.stride(0),draft_tokens.stride(0),self.max_len,
			self.n_blocks,MIN_MATCH=_MIN_MATCH,MAX_MATCH=_MAX_MATCH,BLOCK=_SCORE_BLOCK,K=self.k)
		_prompt_lookup_merge_kernel[(bs,)](
			self.hist,ro,seq_lens,pa,self._last,draft_tokens,draft_tokens if entries is None else entries.tokens,
			self.fired,self.hist.stride(0),draft_tokens.stride(0),self.max_len,self.n_blocks,
			seq_lens if entries is None else entries.run,K=self.k,K_P2=triton.next_power_of_2(self.k),
			NB_P2=triton.next_power_of_2(self.n_blocks),WIDE=1 if entries is None else entries.tokens.shape[1])
		if entries is not None:
			v,n=len(entries.par_cpu),entries.slot.shape[1]
			_copy_assign_kernel[(1,)](entries.nblk,entries.slot,entries.par,entries.offs,entries.run,entries.end,
				seq_lens,entries.order,entries.read_rows,bs,v,N=n,LOG_N=n.bit_length()-1,BLK=self.k+1,
				BS_P2=triton.next_power_of_2(MAX_VERIFY_ENTRIES),V_P2=triton.next_power_of_2(MAX_VERIFY_ENTRIES),num_warps=16)
		return True
	def _hi_blocks(self,req,max_b):
		out,blk=req.output_ids,self.k+1
		if max_b<=0 or len(out)<blk: return 0
		row,pl,bsz=req.kv.req_pool_idx,len(req.origin_input_ids),blk*4
		hb=self._hbytes.get(row)
		if not (hb and hb[0]() is req and hb[1]==pl):
			ow=self._owner.get(row)
			t= (ow[2] if ow and ow[0]() is req and ow[2] is not None else np.asarray(req.origin_input_ids,np.int32)).astype(np.int32,copy=False)
			p1=np.full(1<<18,-1,np.int32)
			if len(t)>=blk:
				u=t.view(np.uint32)
				h= (u[:-self.k]*np.uint32(2654435761)^u[4:len(u)-self.k+4]*np.uint32(2246822519)^u[self.k:]*np.uint32(668265263))>>np.uint32(14)
				po=np.arange(len(h),dtype=np.int32)
				p1[h]=po
				rp=h[p1[h]!=po]
				p1[rp]=~p1[rp]
			hb=self._hbytes[row]=weakref.ref(req),pl,t.tobytes(),p1
		hq= (((out[-blk]&0xFFFFFFFF)*2654435761^ (out[-blk+4]&0xFFFFFFFF)*2246822519^ (out[-1]&0xFFFFFFFF)*668265263)&0xFFFFFFFF)>>14
		tag=int(hb[3][hq])
		nh=tag!=-1
		if not nh:
			le,ri=max(0,len(out)-512),len(out)-2*blk+1
			if ri<=le: return 0
			ta=out[-blk:]
			sl=max(range(blk),key=ta.__getitem__)
			if isinstance(out,list):
				pos=le+sl
				while pos<ri+sl:
					try:
						pos=out.index(ta[sl],pos,ri+sl)
					except ValueError:
						return 0
					if out[pos-sl:pos-sl+blk]==ta: break
					pos+=1
				else:
					return 0
		ob=array("i",out[-min(len(out),512):]).tobytes()
		ndl,pb,p1=ob[-bsz:],hb[2],hb[3]
		idx=ob.rfind(ndl,0,len(ob)-bsz)
		while idx>=0 and idx&3: idx=ob.rfind(ndl,0,idx)
		if idx>=0:
			src,c1=ob,idx+bsz
		else:
			if not nh: return 0
			ci= (tag if tag>=0 else ~tag)*4
			if pb[ci:ci+bsz]==ndl:
				idx=ci
			elif tag>=0:
				return 0
			else:
				idx=pb.rfind(ndl)
				while idx>=0 and idx&3: idx=pb.rfind(ndl,0,idx)
			if idx<0: return 0
			src,c1=pb,idx+bsz
		end=len(src)- (bsz if src is ob else 0)
		ep=src.find(self._eot_b,c1,min(end,c1+max_b*bsz+bsz))
		while ep>=0 and ep&3: ep=src.find(self._eot_b,ep+1,min(end,c1+max_b*bsz+bsz))
		av= ((ep+4 if ep>=0 else end)-c1)//bsz
		if av<=0: return 0
		if src is pb and tag>=0: return min(max_b,av)
		s2,id2=src,src.rfind(ndl,0,idx)
		while id2>=0 and id2&3: id2=src.rfind(ndl,0,id2)
		if id2<0 and src is ob and nh:
			ci= (tag if tag>=0 else ~tag)*4
			s2,id2=pb,ci if pb[ci:ci+bsz]==ndl else -1 if tag>=0 else pb.rfind(ndl)
			while id2>=0 and id2&3: id2=pb.rfind(ndl,0,id2)
		if id2<0: return min(max_b,av)
		c2,ok=id2+bsz,0
		for b in range(min(max_b,av,(len(s2)-c2)//bsz)):
			if src[c1+b*bsz:c1+ (b+1)*bsz]!=s2[c2+b*bsz:c2+ (b+1)*bsz]: break
			ok+=1
		return ok
	def reserve(self,reqs,sizes):
		sizes= [s for s in sizes if s<=MAX_VERIFY_ENTRIES]
		blk,bs,ent=self.k+1,len(reqs),[]
		for i,req in enumerate(reqs):
			row,n,cap=req.kv.req_pool_idx,len(req.output_ids),req.sampling_params.max_new_tokens
			se,inf=self._seen.get(row,(n,blk))
			w=blk
			while w<=n-se<<(n-se>=blk) and w<self.copy_width: w*=2
			if cap is not None: w=max(blk,min(w,(cap-n-inf)//blk*blk))
			self._seen[row]=n,w
			if sizes and w>blk>=5: ent+= [(j,i) for j in range(1,self._hi_blocks(req,w//blk-1)+1)]
		fit=max((s for s in sizes if bs<=s<=bs+len(ent)),default=bs)-bs
		return [(i,j) for j,i in sorted(ent)[:fit]]
	def commit(self,rows,seq_lens,out_tokens,commit_lens):
		self._append(rows,seq_lens,out_tokens,commit_lens,1)
	def _rows_owned(self,reqs):
		ow=True
		for req in reqs:
			own=self._owner.get(req.kv.req_pool_idx)
			if own is None or own[0]() is not req:
				self._owner.pop(req.kv.req_pool_idx,None)
				ow=False
		if not ow and not self._warned_foreign:
			self._warned_foreign=True
			logger.warning("DFLASH prompt lookup skipped a batch with requests it did not prefill.")
		return ow
	def _append(self,rows,starts,tokens,counts,shift):
		bs,k=tokens.shape
		if bs==0: return
		_prompt_lookup_append_kernel[(bs,)](
			self.hist,rows,starts,tokens.contiguous(),rows if counts is None else counts,self._last,self.hist.stride(0),
			self.max_len,SHIFT=shift,HAS_COUNTS=counts is not None,K=k,K_P2=max(256,triton.next_power_of_2(k)))
TREE_T=1.5
TREE= {}
@triton.jit
def _gather(x,idx,r):
	return tl.sum(tl.where(idx[:,None]==r[None,:],x[None,:],0),1)
@triton.jit(do_not_specialize=["bs"])
def _build_kernel(cand_ptr,score_ptr,fired_ptr,tok_ptr,words_ptr,inv_t,bs,S:tl.constexpr,K:tl.constexpr,R:tl.constexpr):
	b=tl.program_id(0)
	rows=tl.arange(0,R)
	anc= (2<<rows)-1
	if tl.load(fired_ptr+b,mask=b<bs,other=1)==0:
		kk=tl.arange(0,K)
		f=tl.full((R,K),float("-inf"),tl.float32)
		r_tok=tl.load(tok_ptr+b*R+rows)
		r_e=tl.zeros((R,),tl.int32)
		anc=tl.where(rows==0,1,0)
		lpn=0.0
		ej=tl.full((),-K,tl.int32)
		for n in tl.static_range(R):
			if n>0:
				p=tl.argmax(tl.max(f,1),0)
				fp=tl.sum(tl.where(rows[:,None]==p,f,0),0)
				c=tl.argmax(fp,0)
				lpn=tl.max(fp,0)
				f=tl.where((rows[:,None]==p)& (kk[None,:]==c),float("-inf"),f)
				ej=tl.sum(tl.where(rows==p,r_e,0),0)+c
				r_e=tl.where(rows==n,ej-c+K,r_e)
				r_tok=tl.where(rows==n,tl.load(cand_ptr+b*S*K+ej),r_tok)
				anc=tl.where(rows==n,tl.sum(tl.where(rows==p,anc,0),0)|1<<n,anc)
			live=ej< (S-1)*K
			s=tl.load(score_ptr+ (b.to(tl.int64)*S*K+ej+K)*K+kk,mask=live,other=0.0)*inv_t
			s=s-tl.max(s,0)
			f=tl.where((rows[:,None]==n)&live,s[None,:]-tl.log(tl.sum(tl.exp(s),0))+lpn,f)
		tl.store(tok_ptr+b*R+rows,r_tok,mask=rows>0)
	tl.store(words_ptr+b*R+rows,(~anc& (1<<rows)-1).to(tl.uint8))
@triton.jit(do_not_specialize=["bs"])
def _walk_kernel(tok_ptr,pred_ptr,words_ptr,prefix_ptr,req_ptr,r2t_ptr,window_ptr,cand_ptr,pick_ptr,rows_ptr,r2t_stride,bs,R:tl.constexpr):
	b=tl.program_id(0)
	r=tl.arange(0,R)
	tok=tl.load(tok_ptr+b*R+r)
	pred=tl.load(pred_ptr+b*R+r)
	anc=~tl.load(words_ptr+b*R+r).to(tl.int32)& (2<<r)-1
	is_anc=anc[:,None]>>r[None,:]&1
	par=tl.max(tl.where((is_anc==1)& (r[None,:]<r[:,None]),r[None,:],0),1)
	hit= (tok==_gather(pred,par,r))| (r==0)
	ok=anc&~tl.sum(tl.where(hit,1<<r,0),0)==0
	depth=tl.where(ok,tl.sum(is_anc,1)-1,-1)
	accept=tl.max(depth,0)
	on=tl.sum(tl.where(r==tl.argmax(depth,0),anc,0),0)>>r&1
	dst=tl.where(on==1,tl.cumsum(on,0)-1,accept+tl.cumsum(1-on,0))
	perm=tl.sum(tl.where(dst[None,:]==r[:,None],r[None,:],0),1)
	tl.store(rows_ptr+b*R+r,b*R+perm)
	tl.store(cand_ptr+b*R+r,tl.where(r<=accept,_gather(tok,perm,r),-1))
	tl.store(pick_ptr+b*R+r,_gather(pred,perm,r))
	slot=_gather(tl.load(window_ptr+b*R+r,mask=b<bs,other=0),perm,r)
	r2t=r2t_ptr+tl.load(req_ptr+b,mask=b<bs,other=0).to(tl.int64)*r2t_stride
	tl.store(r2t+tl.load(prefix_ptr+b,mask=b<bs,other=0)+r,slot.to(r2t_ptr.dtype.element_ty),mask=perm!=r)
class LatticeTree:
	def __init__(self,*,slots,top_k,device,rows=MAX_VERIFY_ENTRIES):
		self.cand=torch.zeros((rows,slots,top_k),dtype=torch.int64,device=device)
		self.scores=torch.zeros((rows,slots,top_k,top_k),dtype=torch.float32,device=device)
		self.no_copy=torch.zeros((rows,),dtype=torch.int32,device=device)
		self.words=torch.zeros((64,slots+1),dtype=torch.uint8,device=device)[:rows]
		TREE[self.words.device]=self.words
		self.picks=torch.zeros((2,rows,slots+1),dtype=torch.int64,device=device)
		self.rows=torch.zeros((rows*(slots+1),),dtype=torch.int64,device=device)
	def use(self,greedy,entries):
		li=bool(greedy and entries<=len(self.words) and TREE.get("ok"))
		if TREE.get("live") and not li: self.words.zero_()
		TREE["live"]=li
		return li
	def save(self,candidate_ids,scores):
		n=min(len(candidate_ids),len(self.cand))
		self.cand[:n].copy_(candidate_ids[:n])
		self.scores[:n].copy_(scores[:n])
	def build(self,draft_tokens,fired,n,prefix_lens,req_pool_indices,runner,window):
		sl,tk=self.cand.shape[1:]
		_build_kernel[(n,)](self.cand,self.scores,self.no_copy if fired is None else fired,draft_tokens,self.words,1.0/TREE_T,len(draft_tokens),S=sl,K=tk,R=sl+1,num_warps=1)
		self._walk,TREE["riders"]= (n,prefix_lens,req_pool_indices,runner,window),0
	def attended(self,cand,layers):
		return cand if TREE["riders"]==layers else cand.masked_fill(self.words[:len(cand)]!=0,-1)
	def walk(self,cand,pred):
		n,pl,rp,ru,wi=self._walk
		r2t=ru.req_to_token_pool.req_to_token
		_walk_kernel[(n,)](cand,pred,self.words,pl,rp,r2t,wi,self.picks[0],self.picks[1],self.rows,r2t.stride(0),len(wi),R=wi.shape[1],num_warps=1)
		ev=ru.shared_read_done_event=torch.cuda.Event()
		ev.record()
		return self.picks[0,:n],self.picks[1,:n]
