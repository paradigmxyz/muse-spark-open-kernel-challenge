import math
import statistics
import os
import logging
import time
import torch
LOCAL = 32
EXPERTS = 256
PLACE_AFTER_TOKENS = 1<<18
logger = logging.getLogger(__name__)
_STATE = {"tokens": 0,"done": False}
def count(st,cnt):
	acc = st.get("place_counts")
	if acc is None:
		if torch.cuda.is_current_stream_capturing():
			return
		acc = st["place_counts"] = torch.zeros(LOCAL,dtype=torch.int64,device=cnt.device)
	acc.add_(cnt)
def maybe_place(heads,group,tokens):
	if _STATE["done"] or torch.cuda.is_current_stream_capturing():
		return
	_STATE["tokens"] += tokens
	if _STATE["tokens"]<PLACE_AFTER_TOKENS or group.world_size*LOCAL!=EXPERTS:
		return
	_STATE["done"] = True
	torch.cuda.synchronize()
	t0 = time.time()
	counts = torch.stack([h.pre.get("place_counts",torch.zeros(LOCAL,dtype=torch.int64,device=h.local_start.device))
		for h in heads])
	every = torch.empty((group.world_size,*counts.shape),dtype=counts.dtype,device=counts.device)
	group.all_gather_into_tensor(every,counts.contiguous())
	loads = every.permute(1,0,2).reshape(len(heads),EXPERTS).cpu()
	speed = (_copy_quota_speed(group,heads[0].pre)
					 if os.environ.get("SGLANG_MUSE_COPY_QUOTAS","1")!="0" else None)
	before = after = moved = 0.0
	pending = []
	for h,load in zip(heads,loads):
		idx,exp = _plan_copies(load,group.world_size)
		new_load = load[idx].view(group.world_size,LOCAL).sum(1)
		mean = float(load.sum())/group.world_size or 1.0
		before += float(load.view(group.world_size,LOCAL).sum(1).max())/mean
		after += float(new_load.max())/mean
		moved += int((idx//LOCAL!=torch.arange(EXPERTS)//LOCAL).sum())
		pending.append((h,idx.to(h.local_start.device),exp,_apply(h,idx.to(h.local_start.device),group)))
	torch.cuda.empty_cache()
	for h,idx,exp,sums in pending:
		_copy(h,idx,exp,group,sums)
		if speed is not None:
			h.pre["cp"]["speed"] = speed
	torch.cuda.synchronize()
	n = len(heads)
	logger.info("expert placement: %d layers re-placed after %d prefill tokens, busiest GPU / mean %.3f -> %.3f "
		"(on the counted steps, before %d hot copies per GPU), %d experts moved per layer, self-check passed, "
		"%.0f ms",
		n,_STATE["tokens"],before/n,after/n,COPIES,moved/n,(time.time()-t0)*1e3)
def _copy_quota_speed(group,st):
	from . import memory_workspace

	arena = memory_workspace._ARENA
	if arena is None or arena.tokens<16384:
		return None
	empty,mod = st['no_zero'],st['mod']
	device = empty.device
	ntiles,tile_rows = 64,256
	rows = ntiles*tile_rows
	tiles,nt,data,_,inter,_ = memory_workspace.acquire(4096,arena.padding,device)
	x,y = data[:rows],data[rows:2*rows]
	gen = torch.Generator(device=device).manual_seed(0)
	x.uniform_(-.125,.125,generator=gen)
	tiles[:ntiles].copy_(torch.tensor([(i//2,i*tile_rows,tile_rows,tile_rows) for i in range(ntiles)],
									 dtype=torch.int32,device=device))
	nt.fill_(ntiles)
	counters = torch.empty(ntiles+1,dtype=torch.int32,device=device)
	addresses = (torch.arange(rows,dtype=torch.int64,device=device).mul_(4096*2).add_(y.data_ptr()))

	def run():
		counters.zero_()
		mod.moe_fused(st['w13r'],st['w2r'],empty,empty,x,inter,y,tiles,nt,st['w13_gs'],st['w2_gs'],
					 st['nsm'],st['smem'],counters[:1],counters[1:],3<<8,empty,addresses,empty,empty,empty)

	for _ in range(4):
		run()
	events = []
	for _ in range(3):
		start = torch.cuda.Event(enable_timing=True)
		end = torch.cuda.Event(enable_timing=True)
		start.record()
		for _ in range(4):
			run()
		end.record()
		events.append((start,end))
	memory_workspace.release()
	events[-1][1].synchronize()
	times = [start.elapsed_time(end)/4 for start,end in events]
	mine = torch.tensor([statistics.median(times)],dtype=torch.float32,device=device)
	every = mine.new_empty(group.world_size)
	group.all_gather_into_tensor(every,mine)
	timings = every.tolist()
	center = statistics.median(timings)
	ratios = [ms/center for ms in timings] if all(math.isfinite(ms) and ms>0 for ms in timings) else [1.]*len(timings)
	weights = [1024 if abs(r-1)<.015 else min(1100,max(970,round(r*1024))) for r in ratios]
	logger.info("MUSE_EXPERT_QUOTA_SPEED weights=%s probe_ms=%s",weights,[round(ms,4) for ms in timings])
	return torch.tensor(weights,dtype=torch.int32,device=device)
def _plan(load,world):
	order = sorted(range(EXPERTS),key=lambda e: (-int(load[e]),e))
	gpu_load,slots = [0]*world,[[] for _ in range(world)]
	for e in order:
		g = min((g for g in range(world) if len(slots[g])<LOCAL),key=lambda g: (gpu_load[g],g))
		slots[g].append(e)
		gpu_load[g] += int(load[e])
	return torch.tensor([e for g in range(world) for e in slots[g]],dtype=torch.int64)
COPIES = 4
def _plan_copies(load,world):
	n = world*COPIES
	hot = sorted(range(EXPERTS),key=lambda e: (-int(load[e]),e))[:n]
	half = load.clone()
	half[hot] = half[hot]//2
	idx = _plan(half,world)
	slot = {int(e): p for p,e in enumerate(idx)}
	gl,exp = half[idx].view(world,LOCAL).sum(1).tolist(),[None]*n
	rest = [e for e in sorted(range(EXPERTS),key=lambda e: (-int(load[e]),e)) if e not in set(hot)]
	for e in hot+rest:
		if None not in exp:
			break
		home = slot[e]//LOCAL
		free = [i for i in range(n) if exp[i] is None and i//COPIES!=home]
		if free:
			i = min(free,key=lambda i: (gl[i//COPIES],i))
			exp[i] = slot[e]
			gl[i//COPIES] += int(half[e])
	return idx,exp
def _copy(head,idx,exp,group,sums):
	pre,ex,dev,r,world = head.pre,head.dec["experts"],idx.device,group.rank_in_group,group.world_size
	t = lambda x: torch.tensor(x,dtype=torch.int64,device=dev)
	mine = range(r*COPIES,(r+1)*COPIES)
	send = [i for i in range(world*COPIES) if exp[i]//LOCAL==r]
	recv = sorted(mine,key=lambda i: (exp[i]//LOCAL,i))
	src = idx[t([exp[i] for i in mine])]
	for name,cname,s in (("wA","w13c",sums[0]),("wB","w2c",sums[1])):
		b = _blocks(ex[name])
		got = b.new_empty((COPIES,b.shape[1]))
		_exchange(got,b.index_select(0,t([exp[i]%LOCAL for i in send])),
			[sum(exp[i]//LOCAL==g for i in mine) for g in range(world)],
			[sum(i//COPIES==g for i in send) for g in range(world)],group)
		got = got.index_select(0,t([recv.index(i) for i in mine]))
		if not torch.equal(got.view(torch.int32).view(COPIES,-1).sum(1,dtype=torch.int64),s[src]):
			raise RuntimeError(head.idx)
		pre[cname] = got.view(-1)
	for name in ("w13_gs","w2_gs"):
		every = pre[name].new_empty(world*LOCAL)
		group.all_gather_into_tensor(every,pre[name].contiguous())
		pre[name+"x"] = torch.cat((pre[name],every[t([exp[i] for i in mine])]))
	of,gpu = torch.full((EXPERTS,),-1,dtype=torch.int32),torch.full((EXPERTS,),-1,dtype=torch.int32)
	for i,e in enumerate(exp):
		of[e],gpu[e] = i,i//COPIES
	if "ctab" in ex:
		ex["ctab"].copy_(torch.tensor([pre["w13c"].data_ptr(),pre["w2c"].data_ptr(),pre["w13_gsx"].data_ptr()+4*LOCAL,
		pre["w2_gsx"].data_ptr()+4*LOCAL]+exp,dtype=torch.int64))
	pre["cp"] = dict(of=of.to(dev),g=gpu.to(dev),exp=t(exp).int(),
		ws=torch.zeros(EXPERTS+3*world*COPIES,dtype=torch.int32,device=dev))
	if os.environ.get("SGLANG_MUSE_COPY_QUOTAS","1")!="0":
		pre["cp"]["hist"] = torch.zeros(world*COPIES*64,dtype=torch.int32,device=dev)
def _blocks(x):
	return x.view(LOCAL,-1)
def _checksums(blocks):
	return blocks.view(torch.int32).view(LOCAL,-1).sum(1,dtype=torch.int64)
def _apply(head,idx,group):
	gate = head.layer.mlp.gate
	w,bias = gate.weight.data,gate.e_score_correction_bias.data
	dec,pre,ex = head.dec,head.pre,head.dec["experts"]
	two = torch.cat((idx,idx+EXPERTS))
	done = set()
	def permute(x,index,dim=0):
		if x.data_ptr() not in done:
			done.add(x.data_ptr())
			x.copy_(x.index_select(dim,index))
	permute(w,idx)
	permute(bias,idx)
	hi,lo = getattr(gate,"_split2_hi",None),getattr(gate,"_split2_lo",None)
	if hi is not None:
		permute(hi,idx,1)
		permute(lo,idx,1)
		wd = gate.weight.data
		gate._split2_key = (wd.data_ptr(),wd.shape,wd._version)
	permute(pre["router_fp32"],idx)
	permute(pre["router_hilo"],two)
	permute(pre["router_bias"],idx)
	r,world = group.rank_in_group,group.world_size
	mine = idx[r*LOCAL:(r+1)*LOCAL].cpu()
	whole = idx.cpu()
	blocks = [_blocks(ex["wA"]),_blocks(ex["wB"])]
	sums = [_checksums(b) for b in blocks]
	every_sums = []
	for s in sums:
		out = torch.empty(world*LOCAL,dtype=s.dtype,device=s.device)
		group.all_gather_into_tensor(out,s)
		every_sums.append(out)
	src_of = whole//LOCAL
	send = [q%LOCAL for p,q in sorted(((p,q) for p,q in enumerate(whole.tolist()) if q//LOCAL==r),
		key=lambda t: (t[0]//LOCAL,t[0]))]
	send_n = [int(((whole//LOCAL==r)&(torch.arange(EXPERTS)//LOCAL==d)).sum()) for d in range(world)]
	recv_order = sorted(range(LOCAL),key=lambda j: (int(src_of[r*LOCAL+j]),j))
	recv_n = [int((src_of[r*LOCAL:(r+1)*LOCAL]==s_).sum()) for s_ in range(world)]
	dev = blocks[0].device
	send_idx = torch.tensor(send,dtype=torch.int64,device=dev)
	recv_idx = torch.tensor(recv_order,dtype=torch.int64,device=dev)
	for b in blocks:
		out = torch.empty_like(b)
		_exchange(out,b.index_select(0,send_idx),recv_n,send_n,group)
		b.index_copy_(0,recv_idx,out)
		del out
	for state,name in ((ex,"gsA"),(ex,"gsB"),(pre,"w13_gs"),(pre,"w2_gs")):
		if state[name].data_ptr() not in done:
			done.add(state[name].data_ptr())
			_permute_local(state,name,idx,group)
	for b,s in zip(blocks,every_sums):
		if not torch.equal(_checksums(b),s[mine.to(s.device)]):
			raise RuntimeError(head.idx)
	if not (torch.equal(pre["router_fp32"],w.float()) and torch.equal(pre["router_bias"],bias.float())
				and torch.equal(pre["router_hilo"][:EXPERTS],w.to(torch.bfloat16))
				and torch.equal(ex["gsA"],pre["w13_gs"]) and torch.equal(ex["gsB"],pre["w2_gs"])
				and dec["router"].data_ptr()==w.data_ptr()
				and (hi is None or (torch.equal(hi,w.to(torch.bfloat16).t()) and dec["router_hi_t"] is hi))):
		raise RuntimeError(head.idx)
	return every_sums
def _exchange(out,x,recv_n,send_n,group):
	comm = getattr(group,"pynccl_comm",None)
	if comm is None:
		torch.distributed.all_to_all_single(out,x,recv_n,send_n,group=group.device_group)
		return
	so = [sum(send_n[:p]) for p in range(len(send_n))]
	ro = [sum(recv_n[:p]) for p in range(len(recv_n))]
	with comm.change_state(enable=True):
		comm.group_start()
		for p in range(group.world_size):
			if send_n[p]:
				comm.send(x[so[p]:so[p]+send_n[p]],p)
			if recv_n[p]:
				comm.recv(out[ro[p]:ro[p]+recv_n[p]],p)
		comm.group_end()
def _permute_local(state,name,idx,group):
	x = state[name]
	every = torch.empty((group.world_size*LOCAL,*x.shape[1:]),dtype=x.dtype,device=x.device)
	group.all_gather_into_tensor(every,x.contiguous())
	r = group.rank_in_group
	x.copy_(every.index_select(0,idx[r*LOCAL:(r+1)*LOCAL]))
