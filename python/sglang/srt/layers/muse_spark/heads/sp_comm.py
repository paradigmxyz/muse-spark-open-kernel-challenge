import torch
import triton
import triton.language as tl
_BR,_BW = 4,2048
BULK_CTAS = 132
_BULK_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define NS 4
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__global__ void __launch_bounds__(32) bulk_push_kernel(const uint8_t* __restrict__ src, const int* __restrict__ ids,
		const int* __restrict__ cg, const long long* __restrict__ ptrs, long long off, int rank, int n, int rb, int world) {
	extern __shared__ __align__(128) uint8_t sm[];
	__shared__ __align__(8) uint64_t bar[NS];
	const int lane = threadIdx.x;
	if (lane == 0) {
		for (int s = 0; s < NS; s++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(sa(&bar[s])));
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncwarp();
	auto load = [&](int row, int s) {
		asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(sa(&bar[s])), "r"(rb) : "memory");
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
								 :: "r"(sa(sm + s * rb)), "l"(src + (size_t)row * rb), "r"(rb), "r"(sa(&bar[s])) : "memory");
	};
	int it = 0;
	if (lane == 0)
		for (int k = 0; k < NS; k++) { const int row = blockIdx.x + k * gridDim.x; if (row < n) load(row, k); }
	for (int row = blockIdx.x; row < n; row += gridDim.x, ++it) {
		const int s = it % NS;
		unsigned m = 0;
		if (lane < 8) {
			const int e = ids[(size_t)row * 8 + lane];
			if (e >= 0) { m = 1u << (e >> 5); if (cg) { const int c = cg[e]; if (c >= 0) m |= 1u << c; } }
		}
		m = __reduce_or_sync(0xffffffffu, m);
		if (lane == 0) {
			const uint32_t ph = (it / NS) & 1;
			asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra W;\n}" :: "r"(sa(&bar[s])), "r"(ph) : "memory");
			for (int j = 0; j < world; j++) {
				const int k = (rank + 1 + j) % world;
				if (m >> k & 1)
					asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
											 :: "l"(ptrs[k] + off + ((long long)rank * n + row) * rb), "r"(sa(sm + s * rb)), "r"(rb) : "memory");
			}
			asm volatile("cp.async.bulk.commit_group;" ::: "memory");
			asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
			const int nx = row + NS * gridDim.x;
			if (nx < n) load(nx, s);
		}
		__syncwarp();
	}
	if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
void bulk_push(torch::Tensor src, torch::Tensor ids, torch::Tensor cg, torch::Tensor ptrs, int64_t off, int64_t rank,
							 int64_t n, int64_t world, int64_t ctas) {
	const int rb = (int)(src.size(1) * src.element_size());
	TORCH_CHECK(rb % 16 == 0 && src.is_contiguous(), "bulk_push: rows");
	static int set = 0;
	if (set < NS * rb) { cudaFuncSetAttribute(bulk_push_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, NS * rb); set = NS * rb; }
	bulk_push_kernel<<<(unsigned)ctas, 32, NS * rb, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)src.data_ptr(), ids.data_ptr<int>(),
			cg.numel() ? cg.data_ptr<int>() : nullptr, (const long long*)ptrs.data_ptr(), (long long)off, (int)rank, (int)n, rb, (int)world);
}
"""
_BULK = None
def _bulk():
	global _BULK
	if _BULK is None:
		import hashlib
		from torch.utils.cpp_extension import load_inline
		_BULK = load_inline("muse_bulk_push_"+hashlib.sha1(_BULK_SRC.encode()).hexdigest()[:12],
			"void bulk_push(torch::Tensor src, torch::Tensor ids, torch::Tensor cg, torch::Tensor ptrs, "
			"int64_t off, int64_t rank, int64_t n, int64_t world, int64_t ctas);",_BULK_SRC,
			functions=["bulk_push"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"])
	return _BULK
@triton.jit
def _on_gpu(ids, g, ok, k, cg=None):
  """[BR]: whether row g's routed experts (ids [rows, 8]) include one on GPU k, or a hot copy of one there (cg
    [256]: the GPU holding expert slot e's copy, or -1); False where not ok."""
  e = tl.load(ids + g.to(tl.int64)[:, None] * 8 + tl.arange(0, 8)[None, :], mask=ok[:, None], other=-1)
  on = (e >> 5) == k
  if cg is not None:
    on = on | (tl.load(cg + tl.maximum(e, 0), mask=e >= 0, other=-1) == k)
  return tl.max(on.to(tl.int32), 1) > 0
@triton.jit(do_not_specialize=["T", "n", "r"])
def _push_kernel(src, ptrs, off, T, n, r, W: tl.constexpr, SCATTER: tl.constexpr, WORLD: tl.constexpr,
                 F32: tl.constexpr, BR: tl.constexpr, BW: tl.constexpr, ids=None, cg=None):
  rows = tl.program_id(0) * BR + tl.arange(0, BR)
  cols = tl.program_id(1) * BW + tl.arange(0, BW)
  dst = off + (r * n + rows).to(tl.int64)[:, None] * W + cols[None, :]
  m = (rows < n)[:, None]
  dt = tl.float32 if F32 else tl.bfloat16
  if SCATTER:
    k = (r + 1 + tl.program_id(2)) % WORLD
    g = k * n + rows
    x = tl.load(src + g.to(tl.int64)[:, None] * W + cols[None, :], mask=m & (g < T)[:, None], other=0.0)
    sm = m
    if ids is not None:
      sm = m & _on_gpu(ids, g, (rows < n) & (g < T), r, cg)[:, None]
    tl.store(tl.load(ptrs + k).to(tl.pointer_type(dt)) + dst, x, mask=sm)
  else:
    x = tl.load(src + rows.to(tl.int64)[:, None] * W + cols[None, :], mask=m)
    for j in tl.static_range(WORLD):
      k = (r + 1 + j) % WORLD
      sm = m
      if ids is not None:
        sm = m & _on_gpu(ids, rows, rows < n, k, cg)[:, None]
      tl.store(tl.load(ptrs + k).to(tl.pointer_type(dt)) + dst, x, mask=sm)
@triton.jit(do_not_specialize=["n", "g0", "T"])
def _sum_kernel(buf, out, n, W: tl.constexpr, WORLD: tl.constexpr, BR: tl.constexpr, BW: tl.constexpr, ids=None,
                g0=0, T=0, cg=None):
  rows = tl.program_id(0) * BR + tl.arange(0, BR)
  cols = tl.program_id(1) * BW + tl.arange(0, BW)
  m = (rows < n)[:, None]
  acc = tl.zeros((BR, BW), tl.float32)
  for k in tl.static_range(WORLD):
    mk = m
    if ids is not None:
      mk = m & _on_gpu(ids, g0 + rows, (rows < n) & (g0 + rows < T), k, cg)[:, None]
    acc += tl.load(buf + (k * n + rows).to(tl.int64)[:, None] * W + cols[None, :], mask=mk,
                   other=0.0).to(tl.float32)
  tl.store(out + rows.to(tl.int64)[:, None] * W + cols[None, :], acc.to(tl.bfloat16), mask=m)
class SpComm:
	def __init__(self,group,cap,regions,dev):
		from torch._C._distributed_c10d import _SymmetricMemory
		self.world,self.rank,self.cap = group.world_size,group.rank_in_group,cap
		self.group = group
		rows = -(-cap//self.world)*self.world
		self.off,total = {},0
		for name,(cols,dtype) in regions.items():
			self.off[name] = (total,cols,dtype)
			total += -(-rows*cols*dtype.itemsize//4096)*4096
		pg = group.cpu_group
		self.buf = _SymmetricMemory.empty_strided_p2p((total,),[1],torch.uint8,dev,pg.group_name)
		if "cl" in self.off:
			off = self.off["cl"][0]
			self.buf[off:off+4096].zero_()
		self.hdl = _SymmetricMemory.rendezvous(self.buf)
		self.ptrs = torch.tensor(list(self.hdl.buffer_ptrs),dtype=torch.int64,device=dev)
		self.bytes = total
		self.ce,self.nce = [torch.cuda.Stream(dev) for _ in range(2)],1
		self.peers = {}
		self.cg = None
	def view(self,name,rows):
		o,cols,dtype = self.off[name]
		return self.buf[o:o+rows*cols*dtype.itemsize].view(dtype).view(rows,cols)
	def _push(self,name,x,T,n,scatter,barrier=True,ids=None,a=0,nall=None,bulk_ctas=None):
		o,cols,dtype = self.off[name]
		if nall is not None:
			o += (self.rank*nall+a-self.rank*n)*cols*dtype.itemsize
		if ids is not None and not scatter and (cols*dtype.itemsize)%16==0 and x.shape[0]>0:
			_bulk().bulk_push(x,ids,self.cg if self.cg is not None else ids.new_empty(0),self.ptrs,o,self.rank,
			n,self.world,BULK_CTAS if bulk_ctas is None else bulk_ctas)
			if barrier:
				self.hdl.barrier(channel=0)
			return
		bw = min(_BW,cols)
		br,nw = (_BR,8) if scatter else (1,16)
		grid = (triton.cdiv(n,br),cols//bw)+((self.world,) if scatter else ())
		_push_kernel[grid](x,self.ptrs,o//dtype.itemsize,T,n,self.rank,W=cols,SCATTER=scatter,
			WORLD=self.world,F32=dtype==torch.float32,BR=br,BW=bw,num_warps=nw,ids=ids,
			cg=self.cg if ids is not None else None)
		if barrier:
			self.hdl.barrier(channel=0)
	def all_gather(self,T,*named):
		for i,(name,x,*ids) in enumerate(named):
			self._push(name,x.contiguous(),T,x.shape[0],False,i==len(named)-1,ids[0] if ids else None)
		return [self.view(e[0],e[1].shape[0]*self.world)[:T] for e in named]
	def mm_push_panels(self,T,x,mm,bands,ids,route,side):
		n = x.shape[0]
		main = torch.cuda.current_stream(x.device)
		width = self.off["p"][1]
		out = x.new_empty((n,width))
		for index,(lo,hi,plan) in enumerate(bands):
			mm(plan,x[lo:hi],out[lo:hi])
			side.wait_stream(main)
			with torch.cuda.stream(side):
				ctas = BULK_CTAS if index==len(bands)-1 else 32
				self._push("p",out[lo:hi],T,hi-lo,False,False,ids[lo:hi],lo,n,bulk_ctas=ctas)
		main.wait_stream(side)
		logits,= self.all_gather(T,route)
		return self.view("p",n*self.world)[:T],logits
	def mm_publish_pack_panels(self,T,x,mm,bands,packet,router,prepare,pack):
		n,main = x.shape[0],torch.cuda.current_stream(x.device)
		receive = getattr(self,"_panel_receive_stream",None)
		if receive is None:
			receive = self._panel_receive_stream = torch.cuda.Stream(device=x.device)
		fences = getattr(self,"_panel_fence_stream",None)
		if fences is None:
			fences = self._panel_fence_stream = torch.cuda.Stream(device=x.device)
		pooled = self.view("p",T)
		owned = pooled[self.rank*n:(self.rank+1)*n]
		with torch.cuda.stream(router):
			self._push("rt",packet,T,n,False,False)
		fences.wait_stream(main)
		fences.wait_stream(router)
		with torch.cuda.stream(fences):
			self.hdl.barrier(channel=6)
		receive.wait_stream(fences)
		with torch.cuda.stream(receive):
			plan = prepare(pooled,self.view("rt",T))
		for lo,hi,tactic in bands:
			mm(tactic,x[lo:hi],owned[lo:hi])
			fences.wait_stream(main)
			with torch.cuda.stream(fences):
				self.hdl.barrier(channel=6)
			receive.wait_stream(fences)
			with torch.cuda.stream(receive):
				pack(plan,lo,hi)
		main.wait_stream(receive)
		return plan
	def _stock_f32(self,rows,cols):
		from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
		comm = self.group.ca_comm
		if not isinstance(comm,CustomAllReduceV2) or getattr(self.group,"_fi_workspace_hint",None) is not None:
			return False
		probe = torch.empty((rows,cols),dtype=torch.bfloat16,device="meta")
		return self.group._resolve_outplace_all_reduce_method(probe)=="ca"
	def _stock_scatter(self,x,n):
		if x.shape[0]!=self.world*n:
			x = torch.cat([x,x.new_zeros((self.world*n-x.shape[0],x.shape[1]))])
		out = x.new_empty((n,x.shape[1]))
		self.group.reduce_scatter_tensor(out,x.contiguous())
		return out
	def reduce_scatter(self,name,x,n,ids=None):
		if not self._stock_f32(x.shape[0],x.shape[1]):
			return self._stock_scatter(x,n)
		o,cols,_ = self.off[name]
		T = x.shape[0]
		self._push(name,x.contiguous(),T,n,True,ids=ids)
		out = torch.empty((n,cols),dtype=torch.bfloat16,device=self.buf.device)
		bw = min(_BW,cols)
		_sum_kernel[(triton.cdiv(n,_BR),cols//bw)](self.view(name,n*self.world),out,n,W=cols,
			WORLD=self.world,BR=_BR,BW=bw,num_warps=8,ids=ids,
			g0=self.rank*n,T=T,cg=self.cg if ids is not None else None)
		return out
	def _peer(self,name,k):
		if (name,k) not in self.peers:
			o,cols,dtype = self.off[name]
			rows = -(-self.cap//self.world)*self.world
			self.peers[name,k] = self.hdl.get_buffer(k,(rows,cols),dtype,o//dtype.itemsize)
		return self.peers[name,k]
	def gather_mm(self,name,x,mm,out):
		W,r,n = self.world,self.rank,x.shape[0]
		main,ce = torch.cuda.current_stream(),self.ce[:self.nce]
		for j in range(1,W):
			k,s = (r+j)%W,ce[j%len(ce)]
			if j<=len(ce):
				s.wait_stream(main)
			with torch.cuda.stream(s):
				self._peer(name,k)[r*n:(r+1)*n].copy_(x)
				self.hdl.put_signal(k,1)
		mm(x,out[r*n:(r+1)*n])
		full = self.view(name,W*n)
		for j in range(1,W):
			k = (r-j)%W
			self.hdl.wait_signal(k,1)
			mm(full[k*n:(k+1)*n],out[k*n:(k+1)*n])
		for s in ce:
			main.wait_stream(s)
		return out
	def all_to_all_ce(self,name,x,n,channel):
		W,r = self.world,self.rank
		main = torch.cuda.current_stream()
		for s in self.ce:
			s.wait_stream(main)
		with torch.cuda.stream(self.ce[0]):
			self.view(name,W*n)[r*n:(r+1)*n].copy_(x[r*n:(r+1)*n])
		for j in range(1,W):
			k = (r+j)%W
			with torch.cuda.stream(self.ce[j%len(self.ce)]):
				self._peer(name,k)[r*n:(r+1)*n].copy_(x[k*n:(k+1)*n])
		for s in self.ce:
			main.wait_stream(s)
		self.hdl.barrier(channel=channel)
		return self.view(name,W*n).view(W,n,-1)
	def mm_reduce_scatter(self,name,a,mm,n,total_tokens=None):
		rows = a.shape[0] if total_tokens is None else total_tokens
		if not self._stock_f32(rows,self.off[name][1]):
			return self._stock_scatter(mm(a[:rows]),n)
		W,r = self.world,self.rank
		main,ce,parts = torch.cuda.current_stream(),self.ce[:self.nce],[]
		for j in list(range(1,W))+[0]:
			k,s = (r+j)%W,ce[j%len(ce)]
			parts.append(mm(a[k*n:(k+1)*n]))
			s.wait_stream(main)
			with torch.cuda.stream(s):
				self._peer(name,k)[r*n:(r+1)*n].copy_(parts[-1])
		for s in ce:
			main.wait_stream(s)
		self.hdl.barrier(channel=0)
		o,cols,_ = self.off[name]
		out = torch.empty((n,cols),dtype=torch.bfloat16,device=self.buf.device)
		bw = min(_BW,cols)
		_sum_kernel[(triton.cdiv(n,_BR),cols//bw)](self.view(name,n*W),out,n,W=cols,WORLD=W,BR=_BR,
			BW=bw,num_warps=8)
		return out
