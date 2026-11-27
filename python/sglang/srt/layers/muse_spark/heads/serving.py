import os
import logging
import time
import gc
from . import memory_workspace
import torch
import triton
import triton.language as tl
from . import placement
HIDDEN,Q_SIZE,D_EXPERT,TOP_K,LOCAL = 8192,1024,4096,8,32
NL = LOCAL+4
CP_MIN_T = 1024
COPY_CLAIM = os.environ.get("SGLANG_MUSE_COPY_CLAIM","1")!="0"
_STATE = {"layers": None,"dec": None,"pre": None,"scratch": None,"perm": None}
def kernels():
	if _STATE['dec'] is None:
		from . import decode,prefill
		prefill._init_lt = lambda st,dev: _prefill_lt(prefill,st,dev)
		_STATE['dec'],_STATE['pre'] = decode,prefill
	return _STATE['dec'],_STATE['pre']
def prepare_layer(w):
	D,P = kernels()
	dec = D.prepare(w)
	ex = dec['experts']
	pre = P.prepare(w,ex)
	assert pre['w13r'].data_ptr()==ex['wA'].data_ptr()
	assert pre['w2r'].data_ptr()==ex['wB'].data_ptr()
	gc.collect()
	torch.cuda.empty_cache()
	return dec,pre
def _all_reduce(x):
	from sglang.srt.distributed import tensor_model_parallel_all_reduce
	return tensor_model_parallel_all_reduce(x)
SHARD_POOLER,SHARD_UNPOOLER,SHARD_MIN_T = True,True,1024
ROWS_SYMM = True
LT_MOE_RS = True
def _row_shard(T):
	if T<(256 if _STATE.get("graph_kv") is not None else SHARD_MIN_T) or not (SHARD_POOLER or SHARD_UNPOOLER):
		return None,T
	g = _STATE.get("tp")
	if g is None:
		from sglang.srt.distributed import get_tp_group
		g = get_tp_group()
	if g.world_size==1:
		return None,T
	return g,-(-T//g.world_size)
def _gathered_rows(H,st,x,name,g,n,T):
	r = g.rank_in_group
	local = H._mm(st,x[r*n:(r+1)*n],name)
	region = {HIDDEN: "x",D_EXPERT: "p"}.get(local.shape[1]) if ROWS_SYMM and local.dtype==torch.bfloat16 else None
	if region is not None and T<=16384:
		out,= _sp_comm(g,T,local.device).all_gather(T,(region,local))
		return out
	out = torch.empty((n*g.world_size,local.shape[1]),dtype=local.dtype,device=local.device)
	g.all_gather_into_tensor(out,local)
	return out[:T]
SP,SP_MIN_T = True,1024
SP_OVERLAP,SP_OVERLAP_MIN_T = True,4096
SP_ROUTED_ROWS = True
SP_ROUTE_GATHER = True
CHUNK_TAIL_LAYERS,CHUNK_TAIL_MIN_T = 18,8192
def take_chunk_tail():
	return _STATE.pop("chunk_tail",None)
def _tp():
	g = _STATE.get("tp")
	if g is None:
		from sglang.srt.distributed import get_tp_group
		g = _STATE["tp"] = get_tp_group()
	return g
def _sp(T):
	if not SP or T<(GRAPH_BUCKETS[0] if _STATE.get("sp1") else SP_MIN_T) or not _STATE.get("sp_layers"):
		return None
	g = _tp()
	if g.world_size==1:
		return None
	return g,-(-T//g.world_size)
def _sp_comm(g,T,dev):
	from sglang.srt.layers.muse_spark.heads.sp_comm import SpComm
	c = _STATE.get("sp_comm")
	if c is None or c.cap<T:
		cap = max(16384,1<<(T-1).bit_length())
		bf = torch.bfloat16
		c = _STATE["sp_comm"] = SpComm(g,cap,dict(x=(HIDDEN,bf),o=(HIDDEN,bf),moe=(D_EXPERT,bf),
			p=(D_EXPERT,bf),lg=(2*256,torch.float32),rt=(16,torch.float32),
			oa=(Q_SIZE,bf),cl=(1,torch.int32)),dev)
	return c
def full_rows(x,T):
	if x.shape[0]==T:
		return x
	g = _tp()
	out = torch.empty((x.shape[0]*g.world_size,*x.shape[1:]),dtype=x.dtype,device=x.device)
	g.all_gather_into_tensor(out,x.contiguous())
	return out[:T]
def tap_rows(x,T):
	from sglang.srt.layers.aux_hidden_states import RowShardedTaps
	from sglang.kernels.ops.speculative.fused_kv_materialize import ROW_PARALLEL_MIN_ROWS
	g = _tp()
	if x.shape[0]==T or not RowShardedTaps.enabled or T<ROW_PARALLEL_MIN_ROWS*g.world_size:
		return full_rows(x,T)
	n = x.shape[0]
	out = torch.empty((n*g.world_size,*x.shape[1:]),dtype=x.dtype,device=x.device)
	out[g.rank_in_group*n : (g.rank_in_group+1)*n] = x
	RowShardedTaps.rows = n
	return out[:T]
class HeadLayer:
	def __init__(self,layer,next_layer,raw):
		self.layer = layer
		A,M,X = layer.self_attn,layer.mlp,layer.mlp.experts
		self.idx = layer.layer_idx
		self.sliding = A.attn.sliding_window_size is not None and A.attn.sliding_window_size>-1
		dev = A.qkv_proj.weight.device
		w = dict(
			qkv_gate=A.qkv_proj.weight.data,
			o=A.o_proj.weight.data,
			attn_residual_gate=layer.post_attention_residual_gate.gate.data,
			pre_ffn_norm=layer.pre_feedforward_layernorm.weight.data,
			router=M.gate.weight.data,
			router_bias=M.gate.e_score_correction_bias.data,
			pooler=M.pre_expert_proj.weight.data,
			pre_expert_norm=M.pre_expert_norm.weight.data,
			w13=raw["w13"],
			w13_sf=raw["w13_sf"],
			w13_gs=raw["w13_gs2"][:,0].float().contiguous(),
			w2=raw["w2"],
			w2_sf=raw["w2_sf"],
			w2_gs=raw["w2_gs"].float().contiguous(),
			post_expert_norm=X.post_expert_norm.weight.data,
			unpooler=M.post_expert_proj.weight.data,
			post_ffn_norm=layer.post_feedforward_layernorm.weight.data,
			ffn_residual_gate=layer.post_feedforward_residual_gate.gate.data,
			next_pre_attn_norm=next_layer.input_layernorm.weight.data,
		)
		self.local_start = torch.tensor([M.local_expert_start],dtype=torch.int32,device=dev)
		self.one = torch.ones((),dtype=torch.float32,device=dev)
		self.qk_scale = float(A.scale_query_by)
		self.experts = None
		w['stock_layer'] = layer
		self.dec,self.pre = prepare_layer(w)
		_bind_stock(self)
	def _kv(self,fb):
		from sglang.srt.model_executor.forward_context import get_attn_backend,get_token_to_kv_pool
		be = get_attn_backend()
		md = be.forward_metadata
		pool = get_token_to_kv_pool()
		k,v = pool.get_key_buffer(self.idx),pool.get_value_buffer(self.idx)
		g = _STATE.get("graph_kv")
		if g is not None:
			sw = self.sliding and getattr(be,"use_sliding_window_kv_pool",False)
			md,pt,loc = g,(g.swa_pt if sw else g.pt),(g.swa_loc if sw else g.loc)
		elif self.sliding and getattr(be,"use_sliding_window_kv_pool",False):
			spt,sloc = getattr(md,"swa_page_table",None),getattr(md,"swa_out_cache_loc",None)
			pt = spt if spt is not None else pool.translate_loc_from_full_to_swa(md.page_table).to(torch.int32)
			loc = sloc if sloc is not None else pool.translate_loc_from_full_to_swa(fb.out_cache_loc)
		else:
			pt,loc = md.page_table,fb.out_cache_loc
		return md,k.view(-1,1,2,64),v.view(-1,1,2,64),pt.to(torch.int32),loc.to(torch.int64)
	def _cfg(self,batch,q_len):
		return dict(batch=batch,q_len=q_len,tokens=batch*q_len,hidden=HIDDEN,num_q_heads=16,num_kv_heads=2,
				head_dim=64,page_size=1,window=2048 if self.sliding else 0,
				rope_theta=500000.0 if self.sliding else 0.0,qk_scale_factor=self.qk_scale,sm_scale=0.125,
				kv_scale=1.0,n_experts=256,top_k=TOP_K,local_experts=LOCAL)
	def forward(self,positions,stream,attn_input,fb):
		if attn_input.shape[0]==0:
			return None
		mode = fb.forward_mode
		if mode.is_target_verify():
			return self._verify(positions,stream,attn_input,fb)
		if mode.is_extend() and not mode.is_mixed():
			return self._prefill(positions,stream,attn_input,fb)
		return None
	def _verify(self,positions,stream,attn_input,fb):
		H,st = _STATE["dec"],self.dec
		md,kc,vc,pt,loc = self._kv(fb)
		T = attn_input.shape[0]
		q_len = 8
		B = T//q_len
		cs = md.cache_seqlens_int32[:B]
		data = dict(stream=stream,attn_input=attn_input,k_cache=kc,v_cache=vc,positions=positions,
			cache_loc=loc[:T],cache_seqlens=cs,cu_seqlens_q=md.cu_seqlens_q[:B+1],scheduler_metadata=None,
			k_scale=self.one,v_scale=self.one,page_table=pt[:B],seq_lens=_verify_seq_lens(fb,cs,q_len),
			local_start=self.local_start,config=self._cfg(B,q_len))
		if not H.in_verify_scope(data['config']):
			return None
		hidden,stream,_ = dec_layer(H,st,data,T,self._sliced_unpool,self.experts)
		return stream,hidden
	def _sliced_unpool(self,y,stream):
		f = _unpool_slice(self.layer.mlp,y)
		if f.shape[-1]==HIDDEN:
			return ('f',f)
		from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import all_gather_norm_residual
		from sglang.srt.runtime_context import get_parallel
		hidden,stream = all_gather_norm_residual(get_parallel().tp_group.ca_comm,f,stream,
			**self.layer._fused_ffn_boundary.jit_kernel_kwargs())
		return ('done',hidden,stream)
	def _prefill(self,positions,stream,attn_input,fb):
		lens = list(fb.extend_seq_lens_cpu)
		T = sum(lens)
		if self.idx==1:
			placement.maybe_place([l._heads for l in _STATE["layers"] if getattr(l,"_heads",None) is not None],
			_tp(),T)
			if O_FULL and placement._STATE["done"] and not _STATE.get("o_full"):
				_STATE["o_full"] = True
				_build_o_full([l._heads for l in _STATE["layers"] if getattr(l,"_heads",None) is not None],_tp())
		if CHUNK_TAIL_LAYERS and T>=CHUNK_TAIL_MIN_T and not torch.cuda.is_current_stream_capturing():
			last = _STATE.get("last_fused") or _STATE.setdefault(
					"last_fused",max(l.layer_idx for l in _STATE["layers"] if getattr(l,"_heads",None) is not None))
			if self.idx==last-CHUNK_TAIL_LAYERS+1:
				_STATE["chunk_tail"] = torch.cuda.Event()
				_STATE["chunk_tail"].record()
		md,kc,vc,pt,loc = self._kv(fb)
		sp = _sp(T)
		if sp is not None and stream.shape[0]==T:
			g,n = sp
			lo = g.rank_in_group*n
			k = max(0,min(n,T-lo))
			s,x = stream.new_zeros((n,HIDDEN)),attn_input.new_zeros((n,HIDDEN))
			s[:k],x[:k] = stream[lo:lo+k],attn_input[lo:lo+k]
			stream,attn_input = s,x
		data = dict(stream=stream,attn_input=attn_input,positions=positions,cache_loc=loc,k_cache=kc,v_cache=vc,
				cache_seqlens=md.cache_seqlens_int32[:len(lens)],page_table=pt[:len(lens)],
				local_start=self.local_start,one=self.one,cfg=self._cfg,
				forward_batch=fb if _STATE.get("graph_kv") is None else None)
		if sp is not None:
			return pre_layer_sp(_STATE["pre"],self.pre,data,lens,self.experts,*sp)
		stream2,hidden = pre_layer(_STATE["pre"],self.pre,data,lens,self.experts)
		return stream2,hidden
def _bind_stock(head):
	for state in (head.dec,head.pre):
		state["stock_layer"] = head.layer
		state["attn_boundary"] = head.layer._fused_attn_boundary
		state["ffn_boundary"] = head.layer._fused_ffn_boundary
		state["stock_router"] = head.layer.mlp.gate
def _attention_boundary(st,stream,branch,total_tokens):
	from sglang.srt.models.muse_spark import _use_split_bf16_router
	dtype = None if _use_split_bf16_router(total_tokens) else torch.float32
	return st["attn_boundary"](stream,branch,branch_dtype=torch.bfloat16,router_dtype=dtype)
def _router_logits(st,hidden,total_tokens,router_input=None):
	from sglang.srt.models.muse_spark import _use_split_bf16_router
	gate = st["stock_router"]
	if _use_split_bf16_router(total_tokens):
		return gate.forward_split2(hidden)
	return gate(hidden.float() if router_input is None else router_input)
def _prefill_router_logits(H,st,h,T,router_input):
	from sglang.srt.models.muse_spark import _use_split_bf16_router
	if _use_split_bf16_router(T):
		return H._mm(st,h,"router",side=True)
	return torch.cat((_router_logits(st,h,T,router_input),h.new_zeros((h.shape[0],256),dtype=torch.float32)),dim=1)
def _ffn_boundary(st,stream,branch):
	boundary = st["ffn_boundary"]
	if boundary is not None:
		return boundary(stream,branch,branch_dtype=torch.bfloat16)
	layer = st["stock_layer"]
	stream = layer.post_feedforward_residual_gate(stream,layer.post_feedforward_layernorm(branch))
	return torch.empty_like(branch),stream,None
def _unpool_slice(M,y):
	from sglang.kernels.ops.communication.muse_spark_all_gather import all_gather
	from sglang.kernels.ops.communication.muse_spark_all_gather import gemm_ag_supported
	from sglang.srt.runtime_context import get_forward,get_parallel
	D,W = _STATE['dec'],M.post_expert_proj.weight
	comm = get_parallel().tp_group.ca_comm
	if y.shape[0]%8 or getattr(get_forward(),"sp_active",False) or not gemm_ag_supported(comm,y,W):
		return M._reduce_and_unpool(y,already_reduced=True)
	n = W.shape[0]//comm.world_size
	ws = W[comm.rank*n:(comm.rank+1)*n]
	if not D._proj_fits(y,ws):
		return M._reduce_and_unpool(y,already_reduced=True)
	local = D._proj(y,ws)
	if M._defers_unpool_gather(comm,y.shape[0]):
		return local
	return all_gather(comm,local,torch.empty(y.shape[0],W.shape[0],dtype=y.dtype,device=y.device),None,None)
def _verify_seq_lens(fb,cs,q_len):
	c = _STATE.get("vsl")
	if c is None or c[0] is not fb:
		c = _STATE["vsl"] = (fb,[])
	for cs0,version,sl in c[1]:
		if cs0 is cs or (cs0.data_ptr()==cs.data_ptr() and cs0.shape==cs.shape):
			if version==cs._version:
				return sl
	sl = cs-q_len
	c[1].append((cs,cs._version,sl))
	return sl
VERIFY_SINGLE_POOL = True
@triton.jit
def _single_verify_router_part(x, weights, partials, BK: tl.constexpr, BE: tl.constexpr):
  expert = tl.program_id(0) * BE + tl.arange(0, BE)
  split = tl.program_id(1)
  row = tl.arange(0, 8)
  k = split * BK + tl.arange(0, BK)
  w = tl.load(weights + expert[:, None] * 8192 + k[None, :])
  h = tl.load(x + row[:, None] * 8192 + k[None, :])
  result = tl.sum(h[:, None, :] * w[None, :, :], axis=2)
  tl.store(partials + (split * 8 + row[:, None]) * 256 + expert[None, :], result)
@triton.jit
def _single_verify_router_sum(partials, logits, KS: tl.constexpr):
  row = tl.program_id(0)
  expert = tl.arange(0, 256)
  result = tl.zeros((256,), tl.float32)
  for split in range(KS):
    result += tl.load(partials + (split * 8 + row) * 256 + expert)
  tl.store(logits + row * 256 + expert, result)
def _single_verify_router(x,w):
	logits = x.new_empty((8,256))
	partials = x.new_empty((8,8,256))
	_single_verify_router_part[(64,8)](x,w,partials,BK=1024,BE=4,num_warps=2)
	_single_verify_router_sum[(8,)](partials,logits,KS=8,num_warps=2)
	return logits
def _single_pooled_slice(H,st,h,router_input,comm):
	w = st["dense"]["pooler"]
	router = st["router"]
	if (w.shape!=(4096,8192) or not w.is_contiguous() or h.shape!=(8,8192)
		or router_input.shape!=h.shape or router_input.dtype!=torch.float32
		or not router_input.is_contiguous() or router.shape!=(256,8192)
		or router.dtype!=torch.float32 or not router.is_contiguous()):
		return None
	ws = w[comm.rank*512:(comm.rank+1)*512]
	local = h.new_empty((8,512))
	nt,nwg,ks,stages = H._proj_plan(8,D_EXPERT,HIDDEN,2,h.device)
	none = H._proj_none(h.device)
	H._proj_module().run(ws,none,h.contiguous(),local,none,none,none,
		nt,nwg,ks,stages,H.PROJ_PRE,False)
	pooled = _gather_after(comm,local,h.new_empty((8,D_EXPERT)))
	st.pop("_proj_router_input",None)
	if not _STATE.get("single_pool_logged"):
		_STATE["single_pool_logged"] = True
		logging.getLogger(__name__).info("MUSE_VERIFY_SINGLE_POOL rows=8 columns=512 router=fp32")
	return pooled,lambda: _single_verify_router(router_input,router)
def _pooled_slice(H,st,h,T,router_input=None):
	c = _STATE.get("ag")
	if c is None:
		return None
	if VERIFY_SINGLE_POOL and T==8 and c.world_size==8 and router_input is not None:
		return _single_pooled_slice(H,st,h,router_input,c)
	if not H.ROUTER_FP32_MAX_TOKENS<T<=256:
		return None
	from sglang.kernels.ops.communication import muse_spark_all_gather as G
	w = st["dense"]["pooler"]
	n = w.shape[0]//c.world_size
	local,out = H._proj(h,w[c.rank*n:(c.rank+1)*n]),h.new_empty((T,w.shape[0]))
	pooled = _gather_after(c,local,out) if VERIFY_GATHER_NO_PDL else G.all_gather(c,local,out)
	st.pop("_proj_router_input",None)
	return pooled,lambda: H._proj(h,st["router_hi_t"],st["router_lo_t"])
VERIFY_GATHER_NO_PDL = True
def _ag_no_pdl(cols,world):
	key = ("ag_no_pdl",cols,world)
	mod = _STATE.get(key)
	if mod is None:
		from sglang.kernels.jit.utils import load_jit,make_cpp_args
		args = make_cpp_args(cols,world,False)
		mod = _STATE[key] = load_jit("muse_spark_all_gather",*args,cuda_files=["muse_spark/all_gather.cuh"],
			cuda_wrappers=[("run",f"MuseSparkAllGather<{args}>::run")],extra_cuda_cflags=["-O3"])
	return mod
def _gather_after(c,local,out):
	_ag_no_pdl(out.shape[1],c.world_size).run(c.obj,local.contiguous(),None,None,out)
	return out
def _pull_buffer(rows,cols):
	from sglang.srt.distributed import get_tp_group
	f = getattr(get_tp_group().ca_comm,"pull_buffer",None)
	return f((rows,cols),torch.bfloat16) if f is not None else None
def _all_reduce_from(x,buf):
	if buf is None or x.data_ptr()!=buf.data_ptr():
		return _all_reduce(x)
	from sglang.srt.distributed import get_tp_group
	return get_tp_group().ca_comm.custom_all_reduce(x)
def dec_layer(H,st,data,tokens,sliced,experts=None):
	qkv = H.qkv_projection(data['attn_input'],st,data)
	buf = _pull_buffer(tokens,HIDDEN)
	a = _all_reduce_from(H.output_projection(H.attention_block(data,qkv,st),st,buf),buf)
	hidden,stream,router_input = H.attention_boundary(data['stream'],a,st,tokens)
	main,side = torch.cuda.current_stream(),st['side_stream']
	side.wait_stream(main)
	pooled_logits = _pooled_slice(H,st,hidden,tokens,router_input)
	if pooled_logits is not None:
		pooled,logits = pooled_logits
	else:
		pooled = H.pooler(hidden,st)
		logits = lambda: H.router_logits(hidden,router_input,st,tokens)  # noqa: E731
	with torch.cuda.stream(side):
		weights,ids = H.routing(logits(),st)
		local_ids = H.local_expert_ids(ids,data['local_start']) if tokens>H.LOCAL_IDS_ON_MAIN_MAX_TOKENS else None
	main.wait_stream(side)
	if not torch.cuda.is_current_stream_capturing():
		for tensor in (weights,ids,local_ids):
			if tensor is not None:
				tensor.record_stream(main)
	if local_ids is None:
		local_ids = H.local_expert_ids(ids,data['local_start'])
	buf = st["experts"]["out"] = _pull_buffer(tokens,D_EXPERT)
	y = _all_reduce_from(H.experts(pooled,weights,local_ids,st),buf)
	if tokens<=H.SLICED_UNPOOL_MAX_TOKENS:
		result = sliced(y,stream)
		if result[0]=='done':
			return result[1],result[2],ids
		f = result[1]
	else:
		r = _gathered_unpool(H,st,y,tokens,stream)
		if r[0]=='done':
			return r[1],r[2],ids
		f = r[1]
	hidden,stream = H.ffn_boundary(stream,f,st)
	return hidden,stream,ids
def pre_layer(H,st,data,lens,experts=None):
	stream,attn_input = data["stream"],data["attn_input"]
	T = attn_input.shape[0]
	dev = attn_input.device
	og = _attention(H,st,data,lens,attn_input)
	buf = _pull_buffer(T,HIDDEN)
	a = _all_reduce_from(H._mm(st,og,"o",out=buf),buf)
	g,n = _row_shard(T)
	rows = n*g.world_size if g is not None else T
	maxtiles = T*TOP_K//32+104
	zb = torch.zeros((NL+1+maxtiles+1+(T*TOP_K+NL*H.MAX_PADDED_ROWS_PER_EXPERT+31)//32,),
		dtype=torch.int32,device=dev)
	h_stock,stream1,router_input = _attention_boundary(st,stream,a,T)
	h_pad = h_stock if rows==T else torch.cat((h_stock,h_stock.new_zeros((rows-T,HIDDEN))))
	h = h_pad[:T]
	main,side = torch.cuda.current_stream(),H.SIDE_STREAM
	side.wait_stream(main)
	with torch.cuda.stream(side):
		logits = _prefill_router_logits(H,st,h,T,router_input)
		ids,lid,pos = (torch.empty((T,TOP_K),dtype=torch.int32,device=dev) for _ in range(3))
		topw = torch.empty((T,TOP_K),dtype=torch.float32,device=dev)
		cnt = zb[:NL]
		st["mod"].pr_route(logits,256,st["router_bias"],data["local_start"],ids,topw,lid,pos,cnt)
		placement.count(st,cnt[:LOCAL])
		_copy_route(st,data,ids,lid,pos,cnt,T)
	p = _gathered_rows(H,st,h_pad,"pooler",g,n,T) if g is not None and SHARD_POOLER else H._mm(st,h,"pooler")
	main.wait_stream(side)
	if not torch.cuda.is_current_stream_capturing():
		for tensor in (logits,ids,lid,pos,topw):
			tensor.record_stream(main)
	if experts is None:
		pass
	shard = g is not None and SHARD_UNPOOLER
	if experts is not None:
		moe = experts(p,topw,lid,True)
		if shard and rows>T:
			moe = torch.cat((moe,moe.new_zeros((rows-T,D_EXPERT))))
	else:
		buf = _pull_buffer(rows if shard else T,D_EXPERT)
		moe = _nvfp4_moe(H,st,p,lid,pos,cnt,topw,T,zb,rows if shard else T,out=buf)
	if shard and ROWS_SYMM and LT_MOE_RS and T<=16384:
		C = _sp_comm(g,T,dev)
		own = C.reduce_scatter("moe",moe[:T],n)
		local = H._mm(st,own,"unpooler")
		f,= C.all_gather(T,("x",local))
	else:
		moe = _all_reduce_from(moe,buf if experts is None else None)
		f = _gathered_rows(H,st,moe,"unpooler",g,n,T) if shard else H._mm(st,moe,"unpooler")
	hidden,stream2,_ = _ffn_boundary(st,stream1,f)
	return stream2,hidden
def _attention(H,st,data,lens,x,qkv=None,og=None):
	positions,loc,kc,vc,cs,pt,one,cfgf = data["positions"],data["cache_loc"],data["k_cache"], \
			data["v_cache"],data["cache_seqlens"],data["page_table"],data["one"],data["cfg"]
	qkv = H._mm(st,x,"qkv") if qkv is None else qkv
	T,dev = qkv.shape[0],qkv.device
	q8 = torch.empty((T,Q_SIZE),dtype=torch.uint8,device=dev)
	if og is None:
		og = torch.empty((T,Q_SIZE),dtype=torch.bfloat16,device=dev)
	i = s = 0
	while i<len(lens):
		L = lens[i]
		e = s+L
		if L==0:
			i += 1
			continue
		cfg = cfgf(1,L)
		pti = pt[i:i+1]
		wgs,ns = H._pfy_plan(L,cfg["window"],pti.shape[1])
		d = dict(positions=positions[s:e],cache_loc=loc[s:e],k_scale=one,v_scale=one,
			config=cfg,page_table=pti,cache_seqlens=cs[i:i+1],k_cache=kc,v_cache=vc)
		att = H._pfx_attention(q8[s:e],st,d,qkv[s:e],ns,wgs)
		H._pfy_ng(att,qkv[s:e],og[s:e],L,ns,False,one,cfg['window'])
		i,s = i+1,e
	return og
O_FULL = True
O_FULL_LAYERS = 60
_O_FULL_PLANS = {}
def _build_o_full(heads,g):
	torch.cuda.synchronize()
	torch.cuda.empty_cache()
	heads = heads[:O_FULL_LAYERS]
	for h in heads:
		w = h.pre["o"]
		parts = torch.empty((g.world_size,*w.shape),dtype=w.dtype,device=w.device)
		g.all_gather_into_tensor(parts,w.contiguous())
		h.pre["o_full"] = parts.permute(1,0,2).reshape(w.shape[0],g.world_size*w.shape[1]).contiguous()
		del parts
	torch.cuda.synchronize()
	torch.cuda.empty_cache()
def _o_rows(H,st,C,og,n,T):
	if st.get("o_full") is None:
		return C.reduce_scatter("o",H._mm(st,og,"o"),n)
	C._push("oa",og.contiguous(),T,n,True)
	return _o_full_mm(st,torch.cat(C.view("oa",n*C.world).view(C.world,n,-1).unbind(0),1))
def _mm_rows(H,st,x,name,w=None):
	D,w = _STATE["dec"],st[H.LT_GEMMS[name][0]] if w is None else w
	return D._proj(x,w) if D is not None and D._proj_fits(x,w) else None if name is None else H._mm(st,x,name)
def _o_full_mm(st,x):
	w = st["o_full"]
	if (y := _mm_rows(None,st,x,None,w)) is not None:
		return y
	out = torch.empty((x.shape[0],w.shape[0]),dtype=torch.bfloat16,device=x.device)
	lt = st.get("lt")
	if lt is not None:
		key = (x.device,x.shape[0])
		if key not in _O_FULL_PLANS:
			rows = x.shape[0]
			plan = -1
			if (rows in (448,832,896) and w.shape==(8192,8192)
				and torch.cuda.get_device_capability(x.device)==(9,0)):
				plan = lt.lt_add(rows,*w.shape,False,0,[66,414,1,0,0,5,35,0,3],0)
			_O_FULL_PLANS[key] = plan if plan>=0 else lt.lt_heur(rows,*w.shape,False,0)
		plan = _O_FULL_PLANS[key]
		if plan!=-1:
			lt.lt_run(plan,x,w,w,out,st["lt_ws"])
			return out
	matmul = torch.backends.cuda.matmul
	previous = matmul.allow_bf16_reduced_precision_reduction
	matmul.allow_bf16_reduced_precision_reduction = False
	try:
		return torch.mm(x,w.t(),out=out)
	finally:
		matmul.allow_bf16_reduced_precision_reduction = previous
def pre_layer_sp(H,st,data,lens,experts,g,n):
	T = sum(lens)
	stream = data["stream"]
	dev = stream.device
	C = _sp_comm(g,T,dev)
	C.cg = st["cp"]["g"] if "cp" in st else None
	if SP_OVERLAP and T>=SP_OVERLAP_MIN_T:
		W = g.world_size
		x = data["attn_input"]
		qkv = torch.empty((W*n,st[H.LT_GEMMS["qkv"][0]].shape[0]),dtype=torch.bfloat16,device=dev)
		def project(x,out):
			H._mm(st,x,"qkv",out=out)
		C.gather_mm("x",x,project,qkv)
		og = torch.empty((W*n,Q_SIZE),dtype=torch.bfloat16,device=dev)
		og[T:].zero_()
		_attention(H,st,data,lens,None,qkv[:T],og[:T])
		if st.get("o_full") is not None:
			x_o = torch.cat(C.all_to_all_ce("oa",og,n,4).unbind(0),1)
			a = _o_full_mm(st,x_o)
		else:
			a = C.mm_reduce_scatter("o",og,lambda x: H._mm(st,x,"o"),n,T)
	else:
		x,= C.all_gather(T,("x",data["attn_input"]))
		a = _o_rows(H,st,C,_attention(H,st,data,lens,x),n,T)
	return _sp_ffn(H,st,data,a,experts,g,n,T,C)
def _pooler_panel_plans(st,h,C):
	weight = st["pooler"]
	lt = st.get("lt")
	if (lt is None or C.world!=8 or st["nsm"]!=132
		or h.shape!=(2048,8192) or weight.shape!=(4096,8192)
		or h.dtype!=torch.bfloat16 or weight.dtype!=h.dtype
		or not h.is_contiguous() or not weight.is_contiguous()):
		return None
	key = ("pooler_panel_plans",h.device,lt)
	if key not in _STATE:
		if torch.cuda.get_device_capability(h.device)!=(9,0):
			_STATE[key] = None
			return None
		sms = st["nsm"]-24
		step = 512
		plan = lt.lt_heur_sm(step,*weight.shape,sms)
		_STATE[key] = None if plan<0 else [(lo,lo+step,plan) for lo in range(0,h.shape[0],step)]
	return _STATE[key]
def _sp_route_rows(st,data,logits,zb,n,dev):
	own,scratch = (torch.empty((n,TOP_K),dtype=torch.int32,device=dev) for _ in range(2))
	own_w = torch.empty((n,TOP_K),dtype=torch.float32,device=dev)
	st["mod"].pr_route(logits,256,st["router_bias"],data["local_start"],own,own_w,scratch,
		scratch,torch.zeros_like(zb[:LOCAL]))
	return own,own_w
def _sp_pack_route(st,logits):
	n = logits.shape[0]
	ids = torch.empty((n,TOP_K),dtype=torch.int32,device=logits.device)
	packed = torch.empty((n,2*TOP_K),dtype=torch.float32,device=logits.device)
	st["mod"].pr_pack(logits,st["router_bias"],ids,packed)
	return ids,packed


def _sp_pack_expert_panels(H,st,data,h,router_input,C,n,T,zb,side,bands):
	dev = h.device
	mod,weight,cp = st["mod"],st["pooler"],st["cp"]
	with torch.cuda.stream(side):
		local_logits = _prefill_router_logits(H,st,h,T,router_input)
		_,packet = _sp_pack_route(st,local_logits)
	peers = _moe_owner_peers(C)
	claim = COPY_CLAIM and cp.get("hist") is not None
	q = torch.zeros(4*NL+28,dtype=torch.int32,device=dev) if claim else None

	def prepare(pooled,routes):
		ids,lid,pos = (torch.empty((T,TOP_K),dtype=torch.int32,device=dev) for _ in range(3))
		topw = torch.empty((T,TOP_K),dtype=torch.float32,device=dev)
		cnt = q[:3*NL] if claim else zb[:NL]
		hist = cp.get("hist")
		if hist is not None:
			mod.cp_route_packed_quota(routes,ids,topw,cp["of"],cp["exp"],cp["ws"],hist,
									 data["local_start"],lid,pos,cnt,cp.get("speed",st["no_zero"]),int(claim))
		else:
			mod.cp_route_packed(routes,ids,topw,cp["of"],cp["exp"],cp["ws"],data["local_start"],lid,pos,cnt)
		work = memory_workspace.acquire(T,H.MAX_PADDED_ROWS_PER_EXPERT,dev)
		rd = torch.empty((work[-1].shape[0],),dtype=torch.int64,device=dev)
		return pooled,topw,lid,pos,cnt,work,rd

	def pack(plan,lo,hi):
		pooled,_,lid,pos,cnt,work,rd = plan
		tiles,ntiles,xt,rrow,_,_ = work
		args = (pooled,st["e_pre_expert_norm"],lid,pos,cnt,xt,rrow,
				tiles,ntiles,3|(16 if claim else 0),rd,n,peers,lo,hi)
		mod.moe_gather_pooled_direct(*args,C.ptrs,C.off["p"][0],C.rank,True)

	def project(tactic,x,out):
		st["lt"].lt_run(tactic,x,weight,weight,out,st["lt_ws"])

	pooled,topw,lid,pos,cnt,work,rd = C.mm_publish_pack_panels(T,h,project,bands,packet,side,prepare,pack)
	if not _STATE.get("pooled_direct_logged"):
		_STATE["pooled_direct_logged"] = True
		logging.getLogger(__name__).info("MUSE_POOLED_DIRECT rows=%d mode=tma",T)
	main = torch.cuda.current_stream(dev)
	topw.record_stream(main)
	rd.record_stream(main)
	claims = (C.ptrs+C.off["cl"][0],q[3*NL:]) if claim else None
	_nvfp4_moe(H,st,pooled,lid,pos,cnt[:NL],topw,T,zb,T,epi=[rd,peers],epi_val=n,prepared=work,claims=claims)
	if claim and not _STATE.get("copy_claim_logged"):
		_STATE["copy_claim_logged"] = True
		v = q.tolist()
		logging.getLogger(__name__).info("MUSE_COPY_CLAIM rows=%d contested_rows=%d contested_tiles=%d won=%d",T,
										 sum(v[NL:2*NL]),sum(x>0 for x in v[NL:2*NL]),v[-1])
	return _moe_owner_combine(H,st,C,topw,T,n,dev)
def _sp_ffn(H,st,data,a,experts,g,n,T,C):
	stream = data["stream"]
	dev = stream.device
	maxtiles = T*TOP_K//32+104
	zb = torch.zeros((NL+1+maxtiles+1+(T*TOP_K+NL*H.MAX_PADDED_ROWS_PER_EXPERT+31)//32,),
		dtype=torch.int32,device=dev)
	h_stock,stream1,router_input = _attention_boundary(st,stream,a,T)
	h = h_stock
	main,side = torch.cuda.current_stream(),H.SIDE_STREAM
	side.wait_stream(main)
	routed = SP_ROUTED_ROWS and experts is None and _routed_rows_ok(data,g)
	rt = routed and SP_ROUTE_GATHER and TOP_K==8
	bands = None
	if (rt and n==2048
		and not torch.cuda.is_current_stream_capturing()):
		bands = _pooler_panel_plans(st,h,C)
	if bands is not None and T==n*C.world==16384 and placement._STATE["done"] and st.get("cp") is not None:
		f = _sp_pack_expert_panels(H,st,data,h,router_input,C,n,T,zb,side,bands)
		f = _mm_rows(H,st,f,"unpooler")
		hidden,stream2,_ = _ffn_boundary(st,stream1,f)
		return stream2,hidden
	if bands is not None:
		with torch.cuda.stream(side):
			logits = _prefill_router_logits(H,st,h,T,router_input)
			own,packed = _sp_pack_route(st,logits)
			route = ("rt",packed)
		weight = st["pooler"]
		p,logits = C.mm_push_panels(T,h,lambda plan,x,out: st["lt"].lt_run(
			plan,x,weight,weight,out,st["lt_ws"]),bands,own,route,side)
		route[1].record_stream(main)
	else:
		with torch.cuda.stream(side):
			logits = _prefill_router_logits(H,st,h,T,router_input)
		p = _mm_rows(H,st,h,"pooler")
		main.wait_stream(side)
		if routed:
			if rt:
				own,packed = _sp_pack_route(st,logits)
				route = ("rt",packed)
			else:
				own,_ = _sp_route_rows(st,data,logits,zb,n,dev)
				route = ("lg",logits)
			p,logits = C.all_gather(T,("p",p,own),route)
		else:
			p,logits = C.all_gather(T,("p",p),("lg",logits))
	ids,lid,pos = (torch.empty((T,TOP_K),dtype=torch.int32,device=dev) for _ in range(3))
	topw = torch.empty((T,TOP_K),dtype=torch.float32,device=dev)
	cnt = zb[:NL]
	if rt:
		st["mod"].pr_local(logits,data["local_start"],ids,topw,lid,pos,cnt)
	else:
		st["mod"].pr_route(logits,256,st["router_bias"],data["local_start"],ids,topw,lid,pos,cnt)
	placement.count(st,cnt[:LOCAL])
	_copy_route(st,data,ids,lid,pos,cnt,T)
	if experts is None:
		pass
	if experts is None and C.world==TOP_K:
		f = _mm_rows(H,st,_moe_epi(H,st,C,p,lid,pos,cnt,topw,T,zb,n),"unpooler")
	else:
		moe = experts(p,topw,lid,True) if experts is not None else _nvfp4_moe(H,st,p,lid,pos,cnt,topw,T,zb,T)
		f = H._mm(st,C.reduce_scatter("moe",moe,n,ids if routed else None),"unpooler")
	hidden,stream2,_ = _ffn_boundary(st,stream1,f)
	return stream2,hidden
def _copy_route(st,data,ids,lid,pos,cnt,T):
	cp = st.get("cp")
	if cp is not None and T>=CP_MIN_T:
		st["mod"].cp_route(ids,cp["of"],cp["exp"],cp["ws"],data["local_start"],lid,pos,cnt)
def _moe_epi(H,st,C,p,lid,pos,cnt,topw,T,zb,n):
	dev = p.device
	epi = [None,_moe_owner_peers(C)]
	_nvfp4_moe(H,st,p,lid,pos,cnt,topw,T,zb,T,epi=epi,epi_val=n)
	return _moe_owner_combine(H,st,C,topw,T,n,dev)
def _moe_owner_peers(C):
	o = C.off["moe"][0]
	peers = getattr(C,"_moe_peers",None)
	if peers is None:
		peers = C._moe_peers = (C.ptrs+o).contiguous()
	return peers
def _moe_owner_combine(H,st,C,topw,T,n,dev):
	C.hdl.barrier(channel=0)
	out = torch.empty((n,D_EXPERT),dtype=torch.bfloat16,device=dev)
	H._owner_combine[(n,)](C.view("moe",n*C.world),topw,st['e_post_expert_norm'],out,T,C.rank*n,H=D_EXPERT,
		num_warps=8)
	return out
_K = {}
def _kernels():
  if not _K:
    import triton
    import triton.language as tl
    @triton.jit
    def entry(e_ptr, w_ptr, s_ptr, a_ptr, eps1, eps2, H: tl.constexpr, NORM1: tl.constexpr):
      r = tl.program_id(0).to(tl.int64)
      c = tl.arange(0, H)
      e = tl.load(e_ptr + r * H + c).to(tl.float32)
      if NORM1:
        h = (e * tl.math.rsqrt(tl.sum(e * e, 0) * (1.0 / H) + eps1)).to(tl.bfloat16).to(tl.float32)
      else:  # the embeddings arrive normalized (the omni wrapper's input_embeds)
        h = e
      tl.store(s_ptr + r * H + c, h)
      a = (h * tl.math.rsqrt(tl.sum(h * h, 0) * (1.0 / H) + eps2)) * tl.load(w_ptr + c).to(tl.float32)
      tl.store(a_ptr + r * H + c, a.to(tl.bfloat16))
    @triton.jit
    def epi(rr_ptr, val_ptr, rd_ptr, N, BLOCK: tl.constexpr):
      i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
      m = i < N
      r = tl.load(rr_ptr + i, mask=m, other=-1)
      tl.store(rd_ptr + r, tl.load(val_ptr + i, mask=m), mask=m & (r >= 0))
    _K.update(entry=entry, epi=epi)
  return _K
def entry_norm(embed_norm,input_norm,e,operator_dtype):
	from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm
	w = input_norm._get_effective_weight() if type(input_norm) is MuseSpark1xRMSNorm else None
	why = ("embedding norm" if embed_norm is not None and (type(embed_norm) is not MuseSpark1xRMSNorm
		or embed_norm.weight is not None) else
		"input norm" if w is None or w.dtype not in (torch.bfloat16,torch.float32) else
		"operator dtype" if operator_dtype!=torch.bfloat16 else
		"input" if (not e.is_cuda or e.dtype!=torch.bfloat16 or e.dim()!=2 or e.shape[1]!=HIDDEN
		or not e.is_contiguous()) else
		"empty" if e.shape[0]==0 else None)
	if why is not None:
		return None
	s = torch.empty(e.shape,dtype=torch.float32,device=e.device)
	a = torch.empty_like(e)
	eps1 = float(embed_norm.eps) if embed_norm is not None else 0.0
	_kernels()["entry"][(e.shape[0],)](e,w,s,a,eps1,float(input_norm.eps),H=HIDDEN,NORM1=embed_norm is not None,
		num_warps=16)
	return s,a
def _nvfp4_moe(H,st,p,lid,pos,cnt,topw,T,zb,rows,epi=None,epi_val=None,out=None,prepared=None,claims=None):
	dev = p.device
	maxtiles = T*TOP_K//32+104
	bf = torch.bfloat16
	fine = 4 if H.X3_MIN_T<=T<4096 else 3 if T>=H.X3_MIN_T else 2
	mod = st['mod']
	if prepared is None:
		tiles,ntiles,xt,rrow,inter,y = memory_workspace.acquire(T,H.MAX_PADDED_ROWS_PER_EXPERT,dev)
		if epi is not None:
			resolve = fine==3 and T>=8192
			rd = torch.empty((y.shape[0],),dtype=torch.int64 if resolve else torch.int32,device=dev)
			args = (p,st['e_pre_expert_norm'],lid,pos,cnt,xt,rrow,tiles,ntiles,fine,rd,epi_val)
			if resolve:
				mod.moe_gather_plan_addr(*args,epi[1])
			else:
				mod.moe_gather_plan_rd(*args)
			epi[0] = rd
		else:
			mod.moe_gather_plan(p,st['e_pre_expert_norm'],lid,pos,cnt,xt,rrow,tiles,ntiles,fine)
	else:
		tiles,ntiles,xt,rrow,inter,y = prepared
	expert_zero = zb[NL:]
	tc = fine==2
	ctr = expert_zero[1+maxtiles:] if tc else st['no_zero']
	mod.moe_fused(st['w13r'],st['w2r'],st.get('w13c',st['no_zero']),st.get('w2c',st['no_zero']),xt,inter,y,
		tiles,ntiles,st.get('w13_gsx',st['w13_gs']),st.get('w2_gsx',st['w2_gs']),
		st['nsm'],st['smem'],expert_zero[:1],expert_zero[1:1+maxtiles],
		fine<<H.MOE_FINE_ORDER_SHIFT,ctr,*(epi if epi is not None else (st['no_zero'],st['no_zero'])),
								*(claims if claims is not None else (st['no_zero'],st['no_zero'])))
	if epi is not None:
		moe = None
	else:
		moe = torch.empty((rows,D_EXPERT),dtype=bf,device=dev) if out is None else out
		moe[T:].zero_()
		H._combine_preloaded_rows[T,](y,rrow,topw,st['e_post_expert_norm'],moe,H=D_EXPERT,
			num_warps=8,PDL=True,ctr_ptr=ctr if tc else None,TC=tc,
			EVP='evict_first' if T>=2048 else '',launch_pdl=True)
	memory_workspace.release()
	return moe
GRAPH_BUCKETS = (*range(384,1008,64),1008)
SP_GRAPH_BUCKETS = (*range(384,1024,128),*range(1024,SP_OVERLAP_MIN_T,256))
class LaterTurnGraphs:
	def __init__(self,layers,taps):
		idx = [i for i,layer in enumerate(layers) if getattr(layer,"_heads",None) is not None]
		self.layers,self.lo,self.hi,self.taps = layers,idx[0],idx[-1],[i for i in taps if idx[0]<=i<=idx[-1]]
		self.on = idx==list(range(idx[0],idx[-1]+1))
		self.graphs,self.replays = {},0
	def _layers(self,s,fb,B,sp1):
		x,a,taps = s.stream[:B],s.attn[:B],[]
		for i in range(self.lo,self.hi+1):
			x,a = self.layers[i]._heads.forward(s.pos[:B],x,a,fb)
			if i in self.taps:
				taps.append(x)
		n = x.shape[0] if sp1 else B
		s.x[:n].copy_(x)
		s.a[:n].copy_(a)
		for t,out in zip(taps,s.t):
			out[:n].copy_(t)
	def _capture(self,stream,attn,fb,dtype,sp1=False):
		from types import SimpleNamespace as NS
		from sglang.srt.distributed.parallel_state import graph_capture
		from sglang.srt.model_executor.forward_context import get_req_to_token_pool
		from sglang.srt.model_executor.runner_utils import pool as P
		if sp1:
			torch.cuda.synchronize()
		torch.cuda.empty_cache()
		t0,dev,R = time.time(),self.s.pos.device if sp1 else stream.device,GRAPH_BUCKETS[-1]
		pool,cs = P.get_or_create_global_graph_memory_pool(torch.cuda),P.get_or_create_global_graph_capture_stream()
		if sp1:
			_sp_comm(_tp(),SP_GRAPH_BUCKETS[-1],dev)
			s = self.s
			self.sp1_graphs = graphs = {}
			self.sp1_keep = []
		else:
			graphs = self.graphs
			W = get_req_to_token_pool().req_to_token.shape[1]+R
			heads = [layer._heads for layer in self.layers[self.lo:self.hi+1]]
			self.full = next(h for h in heads if not h.sliding)
			self.slide = next((h for h in heads if h.sliding),None)
			z = lambda *shape,t=torch.int64: torch.zeros(shape,dtype=t,device=dev)  # noqa: E731
			s = self.s = NS(pos=z(R),ar=torch.arange(1,R+1,device=dev),loc=z(R),swa_loc=z(R),
											pt=z(1,W,t=torch.int32),swa_pt=z(1,W,t=torch.int32),
											cache_seqlens_int32=z(1,t=torch.int32),
											stream=stream.new_zeros((R,stream.shape[1])),attn=attn.new_zeros((R,attn.shape[1])),
											x=stream.new_zeros((R,stream.shape[1])),a=attn.new_zeros((R,attn.shape[1])),
											t=[attn.new_zeros((R,attn.shape[1]),dtype=dtype) for _ in self.taps])
		for B in reversed(GRAPH_BUCKETS):
			s.pos[:B].copy_(torch.arange(B,device=dev))
			s.cache_seqlens_int32.fill_(B)
			if sp1:
				for tensor in (s.loc,s.swa_loc,s.pt,s.swa_pt):
					tensor.zero_()
			sfb = NS(forward_mode=fb.forward_mode,extend_seq_lens_cpu=[B],out_cache_loc=s.loc[:B])
			_STATE["graph_kv"] = s
			if sp1:
				_STATE["sp1"] = True
			try:
				self._layers(s,sfb,B,sp1)
				memory_workspace._ARENA.used = False
				g = torch.cuda.CUDAGraph()
				with graph_capture(stream=cs) as ctx,P.graph_pool_capture_scope(),torch.cuda.graph(
								g,pool=pool,stream=ctx.stream,capture_error_mode="thread_local"):
					self._layers(s,sfb,B,sp1)
				memory_workspace.release()
			finally:
				_STATE["graph_kv"] = None
				if sp1:
					_STATE["sp1"] = False
			graphs[B] = g
			if sp1:
				self.sp1_keep += [v for k,v in _STATE.items() if isinstance(k,tuple) and k[:2]==("moe_epi_val",B)]
		if sp1:
			torch.cuda.synchronize()
			return
		logging.getLogger(__name__).info("fused heads: later-turn graphs for %s tokens, layers %d-%d, captured in %.1f s",
			GRAPH_BUCKETS,self.lo,self.hi,time.time()-t0)
	def _sp_front(self,i,Tb,n):
		st,sp,C = self.layers[i]._heads.pre,self.sp,_STATE["sp_comm"]
		x,= C.all_gather(Tb,("x",sp.attn[:n]))
		_STATE["pre"]._mm(st,x,"qkv",out=sp.qkv[:Tb])
	def _sp_back(self,i,Tb,n):
		heads,sp,C,H = self.layers[i]._heads,self.sp,_STATE["sp_comm"],_STATE["pre"]
		st = heads.pre
		C.cg = st["cp"]["g"] if "cp" in st else None
		a = _o_rows(H,st,C,sp.og[:Tb],n,Tb)
		data = dict(stream=sp.stream[:n],local_start=heads.local_start)
		stream,hidden = _sp_ffn(H,st,data,a,heads.experts,_tp(),n,Tb,C)
		sp.stream[:n].copy_(stream)
		sp.attn[:n].copy_(hidden)
		if i in self.taps:
			sp.t[self.taps.index(i)][:n].copy_(stream)
		if i<self.hi:
			self._sp_front(i+1,Tb,n)
	def _sp_capture(self,stream,attn,dtype):
		from types import SimpleNamespace as NS
		from sglang.srt.distributed.parallel_state import graph_capture
		from sglang.srt.model_executor.runner_utils import pool as P
		torch.cuda.synchronize()
		torch.cuda.empty_cache()
		t0,dev,R,g = time.time(),stream.device,SP_GRAPH_BUCKETS[-1],_tp()
		pool,cs = P.get_or_create_global_graph_memory_pool(torch.cuda),P.get_or_create_global_graph_capture_stream()
		N = R//g.world_size
		_sp_comm(g,R,dev)
		st = self.layers[self.lo]._heads.pre
		self.sp = NS(stream=stream.new_zeros((N,stream.shape[1])),attn=attn.new_zeros((N,attn.shape[1])),
			qkv=attn.new_zeros((R,st[_STATE["pre"].LT_GEMMS["qkv"][0]].shape[0])),
			og=attn.new_zeros((R,Q_SIZE)),t=[attn.new_zeros((N,attn.shape[1]),dtype=dtype)
			for _ in self.taps])
		self.sp_graphs,self.sp_keep = {},[]
		with graph_capture(stream=cs) as ctx:
			for Tb in sorted(SP_GRAPH_BUCKETS,reverse=True):
				n = Tb//g.world_size
				for key,fn in [((Tb,None),lambda: self._sp_front(self.lo,Tb,n))]+[
					((Tb,i),(lambda i=i: self._sp_back(i,Tb,n))) for i in range(self.lo,self.hi+1)]:
					fn()
					memory_workspace._ARENA.used = False
					gr = torch.cuda.CUDAGraph()
					with P.graph_pool_capture_scope(),torch.cuda.graph(gr,pool=pool,stream=ctx.stream,
						capture_error_mode="thread_local"):
						fn()
					memory_workspace.release()
					self.sp_graphs[key] = gr
				self.sp_keep += [v for k,v in _STATE.items() if isinstance(k,tuple) and k[:2]==("moe_epi_val",Tb)]
		torch.cuda.synchronize()
		logging.getLogger(__name__).info("fused heads: SP extend graphs, %d pieces, %.1f s",len(self.sp_graphs),
			time.time()-t0)
	def _sp_run(self,positions,stream,attn,fb,dtype):
		from sglang.srt.model_executor.runner_utils.pool import graph_pool_replay_scope
		lens,T,g,sp = list(fb.extend_seq_lens_cpu),stream.shape[0],_tp(),self.sp
		Tb = next(b for b in SP_GRAPH_BUCKETS if b>=T)
		n,lo = Tb//g.world_size,g.rank_in_group*(Tb//g.world_size)
		k = max(0,min(n,T-lo))
		sp.stream[:n].zero_()
		sp.attn[:n].zero_()
		sp.stream[:k].copy_(stream[lo:lo+k])
		sp.attn[:k].copy_(attn[lo:lo+k])
		sp.og[T:Tb].zero_()
		with graph_pool_replay_scope():
			self.sp_graphs[(Tb,None)].replay()
		for i in range(self.lo,self.hi+1):
			heads = self.layers[i]._heads
			md,kc,vc,pt,loc = heads._kv(fb)
			data = dict(positions=positions,cache_loc=loc,k_cache=kc,v_cache=vc,
				cache_seqlens=md.cache_seqlens_int32[:len(lens)],page_table=pt[:len(lens)],
				one=heads.one,cfg=heads._cfg,
				forward_batch=fb if _STATE.get("graph_kv") is None else None)
			_attention(_STATE["pre"],heads.pre,data,lens,None,sp.qkv[:T],sp.og[:T])
			with graph_pool_replay_scope():
				self.sp_graphs[(Tb,i)].replay()
		memory_workspace.release()
		self.sp_replays = getattr(self,"sp_replays",0)+1
		return sp.stream[:n],sp.attn[:n],{i: t[:n] for i,t in zip(self.taps,sp.t)}
	def run(self,positions,stream,attn,fb,dtype):
		T,mode = stream.shape[0],fb.forward_mode
		if (not self.on or not mode.is_extend() or mode.is_mixed() or mode.is_target_verify()
			or fb.seq_lens_cpu is None or torch.cuda.is_current_stream_capturing()):
			return None
		sp_on = placement._STATE["done"] and _sp(SP_MIN_T) is not None
		if sp_on and not getattr(self,"sp_graphs",None) and T<SP_OVERLAP_MIN_T:
			self._sp_capture(stream,attn,dtype)
		if sp_on and (SP_MIN_T<=T or fb.batch_size>1) and T<=SP_GRAPH_BUCKETS[-1] and fb.extend_seq_lens_cpu is not None:
			if T<SP_MIN_T and not _STATE.get("sp_small_logged"):
				_STATE["sp_small_logged"] = True
				logging.getLogger(__name__).info("MUSE_SP_SMALL_MULTI rows=%d requests=%d",T,fb.batch_size)
			return self._sp_run(positions,stream,attn,fb,dtype)
		if fb.batch_size!=1 or T>GRAPH_BUCKETS[-1]:
			return None
		if not self.graphs:
			self._capture(stream,attn,fb,dtype)
		sp1 = sp_on
		if sp1 and not getattr(self,"sp1_graphs",None):
			self._capture(stream,attn,fb,dtype,sp1=True)
		B,s = next(b for b in GRAPH_BUCKETS if b>=T),self.s
		L = int(fb.seq_lens_cpu[0])
		s.pos[:T].copy_(positions)
		torch.add(s.ar[:B-T],positions[-1],out=s.pos[T:B])
		s.stream[:T].copy_(stream)
		s.attn[:T].copy_(attn)
		for head,pt_s,loc_s in ((self.full,s.pt,s.loc),(self.slide,s.swa_pt,s.swa_loc)):
			if head is not None:
				_,_,_,pt,loc = head._kv(fb)
				pt_s[:,:pt.shape[1]].copy_(pt[:1])
				pt_s[0,L:L+B-T] = 0
				loc_s[:T].copy_(loc)
				loc_s[T:B] = 0
		s.cache_seqlens_int32.fill_(L+B-T)
		from sglang.srt.model_executor.runner_utils.pool import graph_pool_replay_scope
		with graph_pool_replay_scope():
			(self.sp1_graphs if sp1 else self.graphs)[B].replay()
		memory_workspace.release()
		if sp1:
			n = B//_tp().world_size
			self.sp1_replays = getattr(self,"sp1_replays",0)+1
			return s.x[:n],s.a[:n],{i: t[:n] for i,t in zip(self.taps,s.t)}
		self.replays += 1
		return s.x[:T],s.a[:T],{i: t[:T] for i,t in zip(self.taps,s.t)}
def later_turn_graphs(layers,taps):
	g = _STATE.get("ltg")
	if g is None and any(getattr(layer,"_heads",None) is not None for layer in layers):
		g = _STATE["ltg"] = LaterTurnGraphs(layers,taps)
	return g
def register_layers(layers):
	_STATE["layers"] = layers
	_STATE["sp_layers"] = True
def build_from_raw(experts):
	idx = getattr(experts,"_heads_layer_idx",-1)
	layers = _STATE["layers"]
	if layers is None or not 0<idx<len(layers)-1:
		return False
	layer = layers[idx]
	if (torch.cuda.get_device_capability()!=(9,0) or layer.mlp.tp_size!=8
		or layer.mlp.ep_size!=8 or layer.self_attn.qkv_proj.weight.shape!=(2304,HIDDEN)):
		return False
	raw = dict(w13=experts.gate_up_proj.data,w13_sf=experts.gate_up_proj_weight_scale.data,
		w13_gs2=experts.gate_up_proj_weight_scale_2.data,w2=experts.down_proj.data,
		w2_sf=experts.down_proj_weight_scale.data,w2_gs=experts.down_proj_weight_scale_2.data)
	layer = layers[idx]
	layer._heads = HeadLayer(layer,layers[idx+1],raw)
	experts._heads_state = layer._heads.dec
	experts._heads_local_start = layer._heads.local_start
	build_bf16_layers(layers)
	return True
def _gathered_unpool(H,st,y,T,stream):
	c = _STATE.get("ag")
	if c is None or T>256:
		return ('f',H.unpooler(y,st,T))
	from sglang.kernels.ops.communication import muse_spark_all_gather as G,muse_spark_all_gather_norm_residual as N
	w = st["dense"]["unpooler"]
	n = w.shape[0]//c.world_size
	local = H._proj(y,w[c.rank*n:(c.rank+1)*n])
	if st["stock_layer"].mlp._defers_unpool_gather(c,T):
		return ('done',)+tuple(N.all_gather_norm_residual(c,local,stream,**st["ffn_boundary"].jit_kernel_kwargs()))
	return ('f',G.all_gather(c,local,y.new_empty((T,w.shape[0]))))
def build_bf16_layers(layers):
	if "ag" in _STATE or torch.cuda.get_device_capability()!=(9,0):
		return
	_STATE["ag"] = None
	try:
		from sglang.srt.runtime_context import get_parallel
		from sglang.kernels.ops.communication.muse_spark_all_gather import _jit_module
		c = get_parallel().tp_group.ca_comm
		if c is None or c.disabled or not c.has_multicast or c.max_push_size<256*HIDDEN*2:
			raise RuntimeError("push space")
		D,_ = kernels()
		dev = torch.device("cuda",torch.cuda.current_device())
		for m in range(8,257,8):
			D._proj_plan(m,HIDDEN//c.world_size,D_EXPERT,0,dev)
			D._proj_plan(m,D_EXPERT//c.world_size,HIDDEN,0,dev)
		for m in range(16,D.PROJ_STACK_MAX_TOKENS+1,8):
			D._proj_plan(m,D.ROUTER_EXPERTS,HIDDEN,1,dev)
		_jit_module(HIDDEN,c.world_size)
		_jit_module(D_EXPERT,c.world_size)
		if VERIFY_GATHER_NO_PDL:
			_ag_no_pdl(D_EXPERT,c.world_size)
	except Exception as e:
		logging.getLogger(__name__).warning("fused heads: verify unpooler gather off (%r)",e)
		return
	_STATE["ag"] = c
def _decode_base_prepare(w):
	layer = w['stock_layer']
	A,M = layer.self_attn,layer.mlp
	gate = M.gate
	gate._build_split2()
	dev = w['o'].device
	if _STATE.get('rope') is None:
		layers = _STATE['layers']
		rope = next(l.self_attn.rotary_emb for l in layers if l.self_attn.rotary_emb is not None)
		_STATE['rope'] = rope.cos_sin_cache
	if _STATE.get('decode_side') is None:
		_STATE['decode_side'] = torch.cuda.Stream(device=dev)
	return dict(dense={n: w[n] for n in ('qkv_gate','o','pooler','unpooler')},
			router=gate.weight,router_hi_t=gate._split2_hi,router_lo_t=gate._split2_lo,
			routing=M._routing_op(),cos_sin=_STATE['rope'],
			qk_norm=A._fused_qk_norm,o_norm_gate=A._fused_o_norm_gate,
			attn_boundary=layer._fused_attn_boundary,ffn_boundary=layer._fused_ffn_boundary,
			pre_expert_norm=M.pre_expert_norm,side_stream=_STATE['decode_side'])
def _prefill_lt(P,st,dev):
	st['lt'] = P._build_lt()
	key = (str(dev),P.LT_WORKSPACE_BYTES)
	spaces = _STATE.setdefault('prefill_lt_spaces',{})
	if key not in spaces:
		spaces[key] = tuple(torch.empty(P.LT_WORKSPACE_BYTES,dtype=torch.uint8,device=dev) for _ in range(2))
	st['lt_ws'],st['lt_ws_side'] = spaces[key]
def fallback_experts(experts,hidden,weights,ids,pre_norm,ar_workspace=None):
	D = _STATE['dec']
	st = experts._heads_state
	if pre_norm is not None:
		hidden = pre_norm(hidden)
	ids = (ids-experts._heads_local_start)%D.N_EXPERTS
	output = D._stream_kernel_fn(dict(hidden_states=hidden,topk_weights=weights,
		topk_ids=ids,lo_dev=st['experts']['none_i']),st['experts'])
	return _all_reduce(output) if ar_workspace is not None else output
def _routed_rows_ok(data,g):
	if _STATE.get("routed_ok") is None:
		_STATE["routed_ok"] = (int(data["local_start"].reshape(-1)[0])==LOCAL*g.rank_in_group
		and g.world_size*LOCAL==256)
	return _STATE["routed_ok"]
