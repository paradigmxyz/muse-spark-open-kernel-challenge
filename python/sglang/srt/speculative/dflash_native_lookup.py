from __future__ import annotations
import logging
from array import array
import torch
import triton
import triton.language as tl
from sglang.srt.runtime_context import get_parallel
logger = logging.getLogger(__name__)
SLOTS,WAYS,LONG_MATCH,SHORT_MATCH,MAX_BS = 32,16,12,4,32
@triton.jit
def _hash(a, b, c):
  return ((a * 1640531527) ^ (b * 1597334677) ^ (c * 1013904223)) & 32767
@triton.jit
def _index_kernel(hist, ring, ptr, b, end, BLOCK: tl.constexpr):
  while b < end:
    p = b + tl.arange(0, BLOCK)
    m = p < end
    h = _hash(tl.load(hist + p - 2, mask=m, other=0), tl.load(hist + p - 1, mask=m, other=0), tl.load(hist + p, mask=m, other=0))
    tl.store(ring + h * 16 + (tl.atomic_add(ptr + h, 1, mask=m) & 15), p, mask=m)
    b += BLOCK
@triton.jit
def _commit_kernel(pool_p, p2s_p, prefix_p, commit_p, cand_p, stride, hist_p, ring_p, ptr_p, mctx, choice_p, table_p):
  row, col = tl.program_id(0), tl.arange(0, 32)
  cls = tl.load(choice_p + row)
  if cls >= 0:  # this row verified a lookup candidate: pool its advance into the class's mean
    tl.atomic_add(table_p + 2 * cls, tl.load(commit_p + row).to(tl.float32))
    tl.atomic_add(table_p + 2 * cls + 1, 1.0)
  slot = tl.load(p2s_p + tl.load(pool_p + row)).to(tl.int64)
  if slot >= 0:
    n = tl.load(commit_p + row).to(tl.int32)
    p = tl.load(prefix_p + row).to(tl.int32) + col
    m = (col < n) & (p >= 0) & (p < mctx)
    tok, hist = tl.load(cand_p + row * stride + col, mask=m, other=0).to(tl.int64), hist_p + slot * mctx
    tl.store(hist + p, tok, mask=m)
    tl.debug_barrier()
    m2 = m & (p >= 2)
    h = _hash(tl.load(hist + p - 2, mask=m2, other=0), tl.load(hist + p - 1, mask=m2, other=0), tok)
    tl.store(ring_p + slot * 524288 + h * 16 + (tl.atomic_add(ptr_p + slot * 32768 + h, 1, mask=m2) & 15), p, mask=m2)
@triton.jit
def _propose_kernel(pool_p, p2s_p, prefix_p, draft_p, hist_p, ring_p, stats_p, bs, mctx, vocab_size, conf_p, table_p,
                    choice_p, MIN_MATCH: tl.constexpr, LONG: tl.constexpr, HAS_CONF: tl.constexpr, SPLICE: tl.constexpr = 0):
  """One program per row. Overwrite draft[row, 1:8] with the continuation of the row's best earlier match when it is
  expected to advance further than DFlash's own proposal; record the match class taken (or -1) for on_commit.
  The 16 ways' anchors, continuations and 31 preceding tokens are fetched as whole tiles: served histories (67 MB)
  outgrow L2, and one dependent load per way and position cost 105-215 us per round at 32 users."""
  row, way, d, c8 = tl.program_id(0), tl.arange(0, 16), tl.arange(0, 32), tl.arange(0, 8)
  slot = tl.load(p2s_p + tl.load(pool_p + row)).to(tl.int64)
  prefix = tl.load(prefix_p + row).to(tl.int32)
  history = hist_p + tl.maximum(slot, 0) * mctx
  ring = ring_p + tl.maximum(slot, 0) * 524288
  draft = draft_p + row * 8
  anchor = tl.load(draft).to(tl.int64)
  valid = (slot >= 0) & (prefix >= MIN_MATCH) & (prefix < mctx - 8) & (anchor >= 0) & (anchor < vocab_size)
  hashed = _hash(tl.load(history + prefix - 2, mask=valid, other=0), tl.load(history + prefix - 1, mask=valid, other=0), anchor)
  cand = tl.load(ring + hashed * 16 + way, mask=valid & (way < 16), other=-1)
  ok = valid & (cand >= MIN_MATCH - 1) & (cand + 7 < prefix)
  ok &= tl.load(history + cand, mask=ok, other=-1) == anchor
  m7 = ok[:, None] & (c8[None, :] >= 1)  # history may hold ids past the vocabulary (images): never propose those
  token = tl.load(history + cand[:, None] + c8[None, :], mask=m7, other=0)
  ok &= tl.sum(((token < 0) | (token >= vocab_size)).to(tl.int32), 1) == 0
  mm = ok[:, None] & (d[None, :] >= 1) & (cand[:, None] >= d[None, :]) & (prefix >= d[None, :])
  same = mm & (tl.load(history + cand[:, None] - d[None, :], mask=mm, other=-1) ==
               tl.load(history + prefix - d, mask=valid & (d >= 1) & (prefix >= d), other=-2)[None, :])
  length = tl.where(ok, tl.min(tl.where(same | (d[None, :] == 0), 32, d[None, :]), 1), 0)  # up to 32 matching
  key = tl.where(ok & (length >= MIN_MATCH), length.to(tl.int64) * 4294967296 + cand.to(tl.int64), -1)
  best = tl.max(key, 0)  # longest match, then latest position, as the sequential ranking
  hit = best >= 0
  best_len = tl.where(hit, best >> 32, 0).to(tl.int32)
  best_pos = tl.where(hit, best & 4294967295, 0).to(tl.int32)
  cls = tl.where(best_len >= LONG, 0, 1)
  if HAS_CONF:
    # DFlash's expected advance: the bonus token plus, per position, the chance that it and all before are accepted.
    expect = 1.0
    run = 1.0
    for k in tl.static_range(0, 7):
      run *= tl.load(conf_p + row * 7 + k)
      expect += run
    mean = (tl.load(table_p + 2 * cls) + 36.0) / (tl.load(table_p + 2 * cls + 1) + 8.0)  # prior: 8 rounds of 4.5
    hit &= mean > expect
  else:
    hit &= best_len >= LONG
  tl.store(choice_p + row, tl.where(hit, cls, -1))
  mc = hit & (c8 >= 1)
  tl.store(draft + c8, tl.load(history + best_pos + c8, mask=mc, other=0), mask=mc)
  if SPLICE >= 1:
    full = hit & ~hit
    if SPLICE >= 2:
      # Three earlier matches with the best match's whole continuation replace DFlash's proposals.
      cont = tl.load(history + best_pos + c8, mask=valid & (c8 >= 1), other=0)
      agree = tl.sum(((c8[None, :] >= 1) & (token != cont[None, :])).to(tl.int32), 1) == 0
      full = valid & ~hit & (best >= 0) & (tl.sum(((key >= 0) & agree).to(tl.int32), 0) >= 3)
      if SPLICE >= 3:
        # A single match whose agreement fills the whole 32-token window also proposes its continuation.
        full |= valid & ~hit & (best >= 0) & (best_len >= 32)
      tl.store(draft + c8, cont, mask=full & (c8 >= 1))
      tl.atomic_add(stats_p + 3, full.to(tl.int32))
    if valid & ~hit & ~full:
      # Retain DFlash's first proposal and require three earlier continuations
      # with the same first proposal and the same full suffix.
      kept = tl.load(draft + 1)
      first = tl.sum(tl.where(c8[None, :] == 1, token, 0), 1)
      compatible = (key >= 0) & (first == kept)
      suffix_key = tl.max(tl.where(compatible, key, -1), 0)
      if suffix_key >= 0:
        pos = (suffix_key & 4294967295).to(tl.int32)
        suffix = tl.load(history + pos + c8, mask=c8 >= 2, other=0)
        same_suffix = tl.sum(((c8[None, :] >= 2) & (token != suffix[None, :])).to(tl.int32), 1) == 0
        votes = tl.sum((compatible & same_suffix).to(tl.int32), 0)
        if votes >= 3:
          tl.store(draft + c8, suffix, mask=c8 >= 2)
          tl.atomic_add(stats_p + 3, 1)
  if row == 0:
    tl.atomic_add(stats_p, 1)
    tl.atomic_add(stats_p + 1, bs)
  tl.atomic_add(stats_p + 2, hit.to(tl.int32))
class _HistStage:
	def __init__(self,cap: int) -> None:
		self.cap = int(cap)
		self.buf = torch.empty((2,self.cap),dtype=torch.int64,pin_memory=True)
		self.ev,self.half,self.off,self.open = [None,None],0,0,False
		self.calls = self.fallback = 0
	def put(self,dst: torch.Tensor,ids) -> bool:
		n = int(dst.numel())
		if not self.open:
			self.half ^= 1
			if self.ev[self.half] is not None:
				self.ev[self.half].synchronize()
				self.ev[self.half] = None
			self.off,self.open = 0,True
		if self.off+n>self.cap:
			self.fallback += 1
			return False
		v = self.buf[self.half,self.off:self.off+n]
		v.copy_(torch.frombuffer(array("q",ids),dtype=torch.int64))
		dst.copy_(v,non_blocking=True)
		self.off += n
		self.calls += 1
		return True
	def close(self) -> None:
		if self.open and self.off:
			self.ev[self.half] = torch.cuda.Event()
			self.ev[self.half].record()
		self.open = False
class DFlashNativeLookup:
	@classmethod
	def from_worker(cls,worker) -> "DFlashNativeLookup":
		cfg = worker.model_runner.model_config
		return cls(int(worker.model_runner.req_to_token_pool.size),int(cfg.context_len),int(cfg.vocab_size),worker.device)
	def __init__(self,psize: int,mctx: int,vocab_size: int,dev) -> None:
		d = self.dev = torch.device(dev)
		self.vocab_size = vocab_size
		try:
			self.grp = get_parallel().attn_tp_group
		except Exception:
			self.grp = None
		self.ws = 1 if self.grp is None else int(self.grp.world_size)
		self.ld = self.ws<=1 or int(self.grp.rank_in_group)==0
		self.mp,self.mc = max(psize+4,64),max(mctx+64,256)
		self._n = 0
		self._parallel_index = True
		self._parallel_index_logged = False
		self._splice = 3
		if self.ld:
			self.p2s_c = torch.full((self.mp,),-1,dtype=torch.int32,pin_memory=True)
			self.p2s = torch.full((self.mp,),-1,dtype=torch.int32,device=d)
			self.hist = torch.zeros((SLOTS,self.mc),dtype=torch.int64,device=d)
			self.ring = torch.full((SLOTS,32768,WAYS),-1,dtype=torch.int32,device=d)
			self.ptr = torch.zeros((SLOTS,32768),dtype=torch.int32,device=d)
			self.stats = torch.zeros((4,),dtype=torch.int32,device=d)
			self.table = torch.zeros((4,),dtype=torch.float32,device=d)
			self.choice = torch.full((MAX_BS,),-1,dtype=torch.int32,device=d)
			self.s_rid,self.s_pool,self.slen,self.tick = [None]*SLOTS,[-1]*SLOTS,[0]*SLOTS,[0]*SLOTS
			self.p_map,self.in_dec,self.clk,self._dirty = {},set(),0,False
			self.stage = _HistStage(max(self.mc,1<<20))
		logger.info("DFLASH_NATIVE8_LOOKUP configured rank=%s match=%d/%d ways=%d ingest=pinned-async policy=confidence",
				"leader" if self.ld else "follower",SHORT_MATCH,LONG_MATCH,WAYS)
	def _bind(self,p: int,rid,act: set[int]) -> tuple[int,bool]:
		self.clk += 1
		if (cs := self.p_map.get(p)) is not None:
			self.tick[cs] = self.clk
			if self.s_rid[cs]==rid:
				return cs,False
			self.s_rid[cs] = rid
			self.in_dec.discard(cs)
			return cs,True
		if (f := next((i for i in range(SLOTS) if self.s_rid[i] is None),None)) is None:
			cand = [(self.tick[i],i) for i in range(SLOTS) if self.s_pool[i] not in act]
			f = min(cand or [(self.tick[i],i) for i in range(SLOTS)])[1]
			if 0<=(old := self.s_pool[f])<self.mp:
				self.p_map.pop(old,None)
				self.p2s_c[old] = -1
		self.p_map[p],self.s_pool[f],self.s_rid[f],self.tick[f] = f,p,rid,self.clk
		self.in_dec.discard(f)
		self.p2s_c[p],self._dirty = f,True
		return f,True
	def _sync(self,cs: int,req,st: int,end: int,rst: bool) -> None:
		if rst:
			self.ring[cs].fill_(-1)
			self.ptr[cs].zero_()
			st = self.slen[cs] = 0
		buf = getattr(req,"full_untruncated_fill_ids",None)
		if not buf or (end>0 and len(buf)<end):
			buf = getattr(req,"origin_input_ids",None)
		end = min((len(buf)-1 if buf else 0) if end<0 else int(end),self.mc-32)
		if not buf or (av := min(len(buf),end))<=st:
			self.slen[cs] = max(self.slen[cs],max(0,end))
			return
		ids = buf[st:av]
		if not self.stage.put(self.hist[cs,st:av],ids):
			self.hist[cs,st:av].copy_(torch.as_tensor(list(ids),dtype=torch.int64),non_blocking=False)
		if rst and av>=16384 and self._parallel_index:
			_rebuild_lookup_ring(self.hist[cs],self.ring[cs],av)
		else:
			_index_kernel[(1,)](self.hist[cs],self.ring[cs],self.ptr[cs],max(int(st),2),int(av),BLOCK=1024,num_warps=8)
		self.slen[cs] = av
	def on_extend(self,batch,is_ext: bool = True) -> None:
		if not self.ld or not getattr(batch,"reqs",None):
			return
		pl,el = (batch.prefix_lens or [],batch.extend_lens or []) if is_ext else ([],[])
		pool = lambda r: getattr(getattr(r,"kv",None),"req_pool_idx",None)
		act = {int(p) for r in batch.reqs if (p := pool(r)) is not None}
		for i,req in enumerate(batch.reqs):
			if (p := pool(req)) is None or not 0<=int(p)<self.mp:
				continue
			cs,new = self._bind(int(p),getattr(req,"rid",None),act)
			if is_ext:
				plen,elen = (int(pl[i]) if i<len(pl) else 0),(int(el[i]) if i<len(el) else 0)
				rst = new or cs in self.in_dec or self.slen[cs]>plen
				self.in_dec.discard(cs)
				self._sync(cs,req,0 if rst else self.slen[cs],plen+elen,rst)
			else:
				if new:
					self._sync(cs,req,0,-1,True)
				self.in_dec.add(cs)
		if self.stage.open:
			self.stage.close()
		if self._dirty:
			self.p2s.copy_(self.p2s_c,non_blocking=True)
			self._dirty = False
	def propose(self,batch,prefix_lens,draft_tokens,conf=None) -> None:
		bs = int(draft_tokens.shape[0])
		self.on_extend(batch,False)
		if not 0<bs<=MAX_BS:
			if self.ld:
				self.choice.fill_(-1)
			return
		if self.ld:
			_propose_kernel[(bs,)](batch.req_pool_indices,self.p2s,prefix_lens,draft_tokens,self.hist,self.ring,self.stats,
			bs,self.mc,self.vocab_size,self.table if conf is None else conf,self.table,self.choice,
			MIN_MATCH=SHORT_MATCH,LONG=LONG_MATCH,HAS_CONF=conf is not None,SPLICE=self._splice,num_warps=4)
			self._n += 1
		if self.ws>1:
			self.grp.broadcast(draft_tokens,src=0)
	def on_commit(self,batch,prefix_lens,candidates,commit_lens) -> None:
		bs = int(commit_lens.shape[0])
		if self.ld and 0<bs:
			_commit_kernel[(bs,)](batch.req_pool_indices,self.p2s,prefix_lens,commit_lens,candidates,int(candidates.stride(0)),
			self.hist,self.ring,self.ptr,self.mc,self.choice,self.table,num_warps=1)
@triton.jit
def _lookup_index_keys(hist, keys, end, BLOCK: tl.constexpr):
  p = 2 + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
  mask = p < end
  h = _hash(tl.load(hist + p - 2, mask=mask, other=0), tl.load(hist + p - 1, mask=mask, other=0),
            tl.load(hist + p, mask=mask, other=0))
  tl.store(keys + p - 2, h.to(tl.int16), mask=mask)
@triton.jit
def _lookup_fill_sorted_ring(sorted_keys, sorted_positions, ring, size, BLOCK: tl.constexpr):
  i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
  bucket = tl.load(sorted_keys + i, mask=i < size, other=0).to(tl.int32)
  # Each bucket is contiguous and sorted by position. Only its last 16 rows write.
  later = tl.load(sorted_keys + i + 16, mask=i + 16 < size, other=-1)
  keep = (i < size) & (later != bucket)
  # Find the last index in the bucket. Fill from the right so the usual
  # circular writer can start at position zero, with unused slots first.
  offset = tl.full((BLOCK,), 0, tl.int32)
  for delta in tl.static_range(8, 0, -1):
    if delta == 8 or delta == 4 or delta == 2 or delta == 1:
      probe = i + offset + delta
      other = tl.load(sorted_keys + probe, mask=keep & (probe < size), other=-1)
      offset += tl.where(other == bucket, delta, 0)
  position = tl.load(sorted_positions + i, mask=keep, other=0).to(tl.int32) + 2
  tl.store(ring + bucket * 16 + (15 - offset), position, mask=keep)
def _rebuild_lookup_ring(hist,ring,end):
	keys = torch.empty(end-2,dtype=torch.int16,device=hist.device)
	_lookup_index_keys[(triton.cdiv(end-2,256),)](hist,keys,end,BLOCK=256)
	sorted_keys,sorted_positions = torch.sort(keys,stable=True)
	_lookup_fill_sorted_ring[(triton.cdiv(end-2,256),)](sorted_keys,sorted_positions,ring,end-2,BLOCK=256)
