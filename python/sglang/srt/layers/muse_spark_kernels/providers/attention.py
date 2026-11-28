import threading
import torch
from .. import KernelOp,attn_layer_common,lookup,register,sm90
from sglang.srt.layers.attention.graph_variants import DFLASH_COPY_ENTRIES
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_context import get_attn_backend,get_token_to_kv_pool
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import is_in_breakable_cuda_graph
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import get_tc_piecewise_forward_context
from sglang.srt.model_executor.runner_utils.capture_mode import get_capture_attention_variant
from sglang.srt.runtime_context import get_exec,get_flags
from sglang.srt.speculative.dflash_prompt_lookup import TREE
_WINDOW=2048
_covered= {}
_graph_out= {}
_i32_c= {}
_rstream= {}
def _i32(tag,v,dev):
	if len(_i32_c)>8:_i32_c.clear()
	k=tag,tuple(v),dev
	if k not in _i32_c:_i32_c[k]=torch.tensor(v,dtype=torch.int32,device=dev)
	return _i32_c[k]
_build_lock=threading.Lock()
def _build():
	with _build_lock:
		from .. import attention_kernels
		attention_kernels.build()
		return attention_kernels
def _supports_graphed():
	return sm90() and get_exec().graph.cuda_graph_config.prefill.backend==Backend.BREAKABLE
def _layer_covered(attn,backend,pool):
	return attn_layer_common(attn,backend,pool) and attn._fused_qk_norm is not None
def _forward(kernels,attn,positions,qkv,forward_batch):
	co=get_tc_piecewise_forward_context()
	if co is not None and co.forward_batch is not None:
		bt=co.forward_batch
		n=bt.global_num_token_non_padded_cpu
	else:
		bt,n=forward_batch,qkv.shape[0]
	ba=get_attn_backend()
	po=ba.token_to_kv_pool
	key=id(attn),id(ba),id(po)
	cv=_covered.get(key)
	if cv is None: cv=_covered[key]=_layer_covered(attn,ba,po)
	out=_output(qkv,attn.q_size,n)
	if not (cv and _fused(kernels,attn,ba,po,positions,qkv,bt,n,out)): _stock(attn,ba,positions,qkv,bt,n,out)
	return out
def _output(qkv,width,n):
	T=qkv.shape[0]
	if not is_in_breakable_cuda_graph():
		out=qkv.new_empty((T,width))
		if n<T:out[n:].zero_()
		return out
	e=_graph_out.get((qkv.device,qkv.dtype,width))
	if e is None or e[0].shape[0]<T: e=_graph_out[qkv.device,qkv.dtype,width]= [qkv.new_zeros((T,width)),{},0]
	if n<T and (e[2]>n or get_flags().dp.capturing_prefill_graph):
		e[0][n:max(T,e[2])].zero_();e[2]=n
	elif n>e[2]:e[2]=n
	return e[1].setdefault(T,e[0][:T])
_k_norms= {}
def _qk_norm_and_store(attn,backend,positions,qkv,batch,n,want_q=False,kv=None):
	la=attn.attn
	no,src=attn._fused_qk_norm,qkv
	if not want_q:
		key=attn.head_dim,attn.num_kv_heads,attn.norm_eps
		if key not in _k_norms: _k_norms[key] = type(no)(head_dim=key[0],num_q_heads=0,num_kv_heads=key[1],eps=key[2])
		no,src=_k_norms[key],qkv if qkv.shape[1]==2*attn.kv_size else qkv[:,attn.q_size:]
	pos=batch.positions if batch.positions is not None else positions
	ar= (src,pos[:n],attn.rotary_emb.cos_sin_cache) if attn.rotary_emb is not None else (src,)
	if kv is not None:
		no._forward_triton(*ar,kv_store=kv,store_k=False)
		return None
	q,k=no(*ar) if want_q else no._forward_triton(*ar)
	k=k.view(-1,la.tp_k_head_num,la.qk_head_dim)
	v= (qkv[:,attn.q_size:] if want_q else src)[:,attn.kv_size:2*attn.kv_size]
	v=v.view(-1,la.tp_v_head_num,la.v_head_dim)
	loc=batch.out_cache_loc
	batch.out_cache_loc=loc[:n]
	try:
		backend.token_to_kv_pool.set_kv_buffer(la,KVWriteLoc.for_layer(batch,la,swa_loc=backend.forward_metadata.swa_out_cache_loc),k,v,la.k_scale,la.v_scale)
	finally:
		batch.out_cache_loc=loc
	return q,k,v
def store_kv(attn,positions,hidden_states,batch):
	ba=get_attn_backend()
	po=ba.token_to_kv_pool
	va="sliding" if attn.attn.sliding_window_size>0 else "full"
	if (is_in_breakable_cuda_graph() or torch.cuda.is_current_stream_capturing() or get_tc_piecewise_forward_context()
		is not None or not (lookup("muse_attention_extend",len(positions),va) and _layer_covered(attn,ba,po))):
		return False
	from sglang.srt.layers import layernorm_sp
	qkv=layernorm_sp.sp_kv_proj(attn.qkv_proj,hidden_states,attn.q_size,attn.kv_size)
	if qkv is None: qkv,_ = attn.qkv_proj(hidden_states)
	if not _fused(None,attn,ba,po,positions,qkv,batch,len(qkv),None):
		_qk_norm_and_store(attn,ba,positions,qkv,batch,len(qkv))
		po.get_kv_buffer(attn.attn.layer_id)
	return True
def _fused(kernels,attn,backend,pool,positions,qkv,batch,n,out):
	la=attn.attn
	md=backend.forward_metadata
	lens,prefix=batch.extend_seq_lens_cpu,batch.extend_prefix_lens_cpu
	if (md is None or getattr(md,"swa_spec_metadata",None) is not None
		or lens is None or prefix is None or len(lens)!=len(prefix)
		or sum(lens)!=n or min(lens)<=0 or qkv.dtype!=torch.bfloat16 or qkv.stride()!= (2304 if out is not None else qkv.shape[1],1)):
		return False
	sl=la.sliding_window_size>0
	ri=getattr(batch.sampling_info,"riders",None)
	r,tl=ri[1:3] if ri else (0,[])
	b,tr=len(tl),TREE.get(qkv.device) if TREE.get("live") else None
	ve=r>= (16 if tr is None else 8) and lens[-b:]==tl and lookup("muse_attention_verify",r,"sliding" if sl else "full")
	h=len(lens)- (b if ve else 0)
	un=len(set(lens[:h]))==1 and len(set(prefix[:h]))==1
	wi=max(p+l for p,l in zip(prefix[:h],lens[:h]))
	mt=64 if sl else 128
	if not ve and sum(lens[:h])<mt*h or not (un or sl or h*wi<=1<<21): return False
	swa=sl and backend.use_sliding_window_kv_pool
	ta=md.swa_page_table if swa else md.page_table
	if swa and ta is None: ta=pool.translate_loc_from_full_to_swa(md.page_table).to(torch.int32)
	if ta is None or ta.dtype!=torch.int32 or ta.shape[0]!=len(lens): return False
	loc=md.swa_out_cache_loc if swa else batch.out_cache_loc
	kc,vc=pool.get_kv_buffer(la.layer_id)
	pre,ql=batch.extend_prefix_lens,batch.extend_seq_lens
	if pre is None or pre.dtype!=torch.int32 or pre.device!=qkv.device or pre.shape[0]!=len(lens): pre=_i32(0,prefix,qkv.device)
	rf=None
	if ve:
		if max(kc.numel(),vc.numel())>=1<<31: return False
		u,vi=n-r,batch.__dict__.setdefault("_rider_views",{})
		if sl not in vi: vi[sl]=loc[u:n].to(torch.int64,copy=True),batch.seq_lens[-b:].to(torch.int32)-8,ta[-b:].clone(),None if tr is None else tr[:b].clone()
		rl,seq,rt,wo=vi[sl]
		cs,rou=attn.rotary_emb and attn.rotary_emb.cos_sin_cache,None if out is None else out[u:n].view(b,8,1024)
		if sl and rou is not None and u>0 and 1<=b<=64 and not torch.cuda.is_current_stream_capturing() and 64<=ve.args[0]._consts(qkv.device)[1]<=160:
			rs=_rstream.get(qkv.device) or _rstream.setdefault(qkv.device,torch.cuda.Stream(device=qkv.device))
			rs.wait_stream(torch.cuda.current_stream())
			rf=rs,qkv[u:n],rl,seq,rt,wo,cs,rou
		else:
			if ve.args[0].verify_attention(qkv[u:n],rl,seq,kc,vc,rt,sl,la.scaling,cs,pdl=False,tree=wo,out=rou) is None: return False
		if tr is not None: TREE["riders"]+=1
		lens,prefix,n,pre,ta=lens[:h],prefix[:h],u,pre[:h],ta[:h]
		ql=ql if ql is None else ql[:h]
	kw= {}
	if not un:
		if ql is None or ql.dtype!=torch.int32 or ql.device!=qkv.device or ql.shape[0]!=len(lens): ql=_i32(1,lens,qkv.device)
		kw=dict(ql=ql,var=tuple(zip(lens,prefix)))
	ro=getattr(batch,"rows_only_layer",-1)==la.layer_id or (
		is_in_breakable_cuda_graph() and getattr(attn,"_last_unselected",False) and not batch.is_prefill_only
		and batch.sampling_info is not None and batch.sampling_info.is_all_greedy
		and not getattr(batch,"return_hidden_states_before_norm",False)
		and (not batch.return_logprob or all(s>=l for s,l in zip(batch.extend_logprob_start_lens_cpu or (),lens)))
		and (not batch.capture_hidden_mode or getattr(attn,"_taps",False) and get_exec().features.aux_hidden_state_capture is None)
		and not get_exec().features.enable_return_routed_experts)
	if ro and (ve or r<=8): kw["lastq"]=ri[3] if len(ri or ())>3 else 1
	qkv=qkv[:n]
	kv=None
	if not get_flags().dp.capturing_prefill_graph and kc.is_contiguous() and vc.is_contiguous(): kv=kc.view(len(kc),-1),vc.view(len(vc),-1),loc[:n]
	_qk_norm_and_store(attn,backend,positions,qkv,batch,n,kv=kv)
	if out is None: return True
	wn=_WINDOW if sl else 0
	if ta.shape[1]!=wi: ta=ta[:,:wi]
	from sglang.srt.layers import layernorm_sp
	t=len(out)
	bcg=is_in_breakable_cuda_graph()
	ok=n>0 and "lastq" not in kw and n+ (r if ve else 0)<=t and layernorm_sp.runs_sp(batch.forward_mode,t) if bcg else n+ (r if ve else 0)==t
	st=layernorm_sp.sp_row_store_target(attn.o_proj,t) if ok else None
	if st is not None: kw.update(own=st.owners,own_rows=-(-t//st.world),own_k0=st.rank*attn.q_size)
	kernels.extend_attention(qkv,pre,ta,kc,vc,wn,la.scaling,out[:n],cos_sin=attn.rotary_emb and attn.rotary_emb.cos_sin_cache,**kw)
	if st is not None:
		if bcg:
			st.rows_stored_dev.fill_(n)
		else:
			st.rows_stored=n
	if rf is not None:
		rs,qr,rl,seq,rt,wo,cs,rou=rf
		with torch.cuda.stream(rs):
			ve.args[0].verify_attention(qr,rl,seq,kc,vc,rt,sl,la.scaling,cs,pdl=False,tree=wo,out=rou)
		torch.cuda.current_stream().wait_stream(rs)
	return True
def _stock(attn,backend,positions,qkv,batch,n,out):
	qkv=qkv[:n]
	q,k,v=_qk_norm_and_store(attn,backend,positions,qkv,batch,n,want_q=True)
	pos,loc,buf=batch.positions,batch.out_cache_loc,getattr(batch,"_attn_output",None)
	batch.out_cache_loc,batch._attn_output=loc[:n],None
	if pos is not None: batch.positions=pos[:n]
	try:
		o=backend.forward(q,k,v,attn.attn,batch,save_kv_cache=False)
	finally:
		batch.out_cache_loc,batch.positions,batch._attn_output=loc,pos,buf
	out[:n]=attn._fused_o_norm_gate(o.reshape(n,-1),qkv[:,attn.q_size+2*attn.kv_size:])
register(KernelOp(name="muse_attention_extend",op="muse_attention_extend",min_tokens=4097,build=_build,forward=_forward,supports=sm90))
register(KernelOp(name="muse_attention_extend_graphed",op="muse_attention_extend",min_tokens=64,max_tokens=4096,priority=1,build=_build,forward=_forward,supports=_supports_graphed))
_DRAFT_TOKENS=8
_verify_covered= {}
def _verify_layer_covered(attn,backend,pool):
	rp=attn.rotary_emb
	tr=getattr(backend,"kv_index_translator",None)
	return (
		attn_layer_common(attn,backend,pool) and ( attn.attn.sliding_window_size<=0 or (
		rp.cos_sin_cache.dtype==torch.float32 and rp.cos_sin_cache.dim()==2 and rp.cos_sin_cache.shape[1]==64
		and rp.cos_sin_cache.is_contiguous())) and getattr(backend,"topk",1)<=1
		and getattr(backend,"speculative_num_draft_tokens",None)==_DRAFT_TOKENS
		and not getattr(tr,"is_translating",True))
def _aligned(*tensors):
	return all(t.data_ptr()%16==0 for t in tensors)
def _verify_forward(kernels,attn,positions,qkv,forward_batch):
	ba,po=get_attn_backend(),get_token_to_kv_pool()
	key=id(attn),id(ba),id(po)
	co=_verify_covered.get(key)
	if co is None: co=_verify_covered[key]=_verify_layer_covered(attn,ba,po)
	out=_verify_fused(kernels,attn,positions,ba,po,qkv,forward_batch) if co else None
	if out is None and TREE.get("live"): raise RuntimeError("verify attention declined with live tree words")
	TREE["ok"]=out is not None and TREE.get("ok",True)
	return out
def _verify_fused(kernels,attn,positions,backend,pool,qkv,forward_batch):
	la,rp=attn.attn,attn.rotary_emb
	md=backend.forward_metadata
	T=qkv.shape[0]
	seq=forward_batch.seq_lens
	if md is None or getattr(md,"swa_spec_metadata",None) is not None or getattr(md,"local_attn_metadata",None) is not None or T!=_DRAFT_TOKENS*seq.shape[0] or qkv.dtype!=torch.bfloat16 or qkv.stride()!= (2304,1):
		return None
	kc,vc=pool.get_kv_buffer(la.layer_id)
	if kc.numel()>=1<<31 or vc.numel()>=1<<31: return None
	if la.sliding_window_size>0 and backend.use_sliding_window_kv_pool:
		ta,loc=md.swa_page_table,md.swa_out_cache_loc
		if ta is None or loc is None: return None
		loc=loc[:T]
	else:
		ta,loc=md.page_table,forward_batch.out_cache_loc
	seq=getattr(forward_batch,"seq_lens_i32",None)
	if seq is None: return None
	cs=None if rp is None else rp.cos_sin_cache
	if not _aligned(qkv,loc,seq,ta,kc,vc,*[] if cs is None else [cs]) or loc.dtype!=torch.int64: return None
	co=getattr(forward_batch.spec_info,"copy_entries",False) or get_capture_attention_variant()==DFLASH_COPY_ENTRIES
	if co:
		key=attn.head_dim,attn.num_kv_heads,attn.norm_eps
		no=_k_norms.get(key)
		if no is None: no=_k_norms[key] = type(attn._fused_qk_norm)(head_dim=key[0],num_q_heads=0,num_kv_heads=key[1],eps=key[2])
		no._forward_triton(qkv[:,attn.q_size:],None if cs is None else positions,cs,pdl=2,store_k=False,kv_store=(kc.view(kc.shape[0],-1),vc.view(vc.shape[0],-1),loc))
	out=kernels.verify_attention(qkv,loc,seq,kc,vc,ta,la.sliding_window_size>0,la.scaling,cs,tree=TREE.get(qkv.device),copies=co)
	return None if out is None else out.view(T,-1)
register(KernelOp(name="muse_attention_verify",op="muse_attention_verify",build=_build,forward=_verify_forward,min_tokens=_DRAFT_TOKENS,max_tokens=_DRAFT_TOKENS*64,supports=sm90))
