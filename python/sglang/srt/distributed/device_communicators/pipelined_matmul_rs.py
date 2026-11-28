# SPDX-License-Identifier: Apache-2.0
import torch
import torch.distributed as dist
import triton
import triton.language as tl
_BLOCK = 1024
_STAGING_SLOTS = 3
BARRIER_TIMEOUT_MS = 600_000
@triton.jit
def _fold_kernel(partials, out_ptr, numel, BLOCK: tl.constexpr):
	offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
	mask = offsets < numel
	folded = tl.load(partials[0] + offsets, mask=mask)
	for i in tl.static_range(1, len(partials)):
		partial = tl.load(partials[i] + offsets, mask=mask)
		folded = (folded.to(tl.float32) + partial.to(tl.float32)).to(out_ptr.dtype.element_ty)
	tl.store(out_ptr + offsets, folded, mask=mask)
def _fold(partials, out, block=_BLOCK, num_warps=4):
	numel = out.numel()
	_fold_kernel[(triton.cdiv(numel, block),)](tuple(partials), out, numel, BLOCK=block, num_warps=num_warps)
@triton.jit(do_not_specialize=["rank", "shard_rows"])
def _scatter_matmul_kernel(x_desc, w_desc, owner_slots, rank, shard_rows, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PROGRAMS: tl.constexpr):
	world: tl.constexpr = len(owner_slots)
	rows = shard_rows * world
	num_m = tl.cdiv(rows, BM)
	first = (rank * shard_rows + rows - 1) % rows // BM
	for tile in tl.range(tl.program_id(0), num_m * (N // BN), PROGRAMS, flatten=True):
		m = (first - tile // (N // BN) + num_m) % num_m
		acc = tl.zeros((BM, BN), dtype=tl.float32)
		for k in range(0, K, BK):
			acc = tl.dot(x_desc.load([m * BM, k]), w_desc.load([tile % (N // BN) * BN, k]).T, acc)
		rm = m * BM + tl.arange(0, BM)
		owner = rm // shard_rows
		base = owner_slots[0]
		for peer in tl.static_range(1, world):
			base = tl.where(owner == peer, owner_slots[peer], base)
		base = tl.multiple_of(base, 16)
		row = ((rank + world - 1 - owner) % world * shard_rows + rm - owner * shard_rows).to(tl.int64) * N
		col = tile % (N // BN) * BN + tl.arange(0, BN)
		tl.store(base[:, None] + row[:, None] + col[None, :], acc.to(tl.bfloat16), mask=rm[:, None] < rows)
_SCATTER_BLOCK = (128, 128, 64)
class PipelinedMatmulReduceScatter:
	def __init__(self, *, group, max_chunk_elems, device):
		import torch.distributed._symmetric_memory as symm_mem
		self._world_size = group.size()
		self._rank = group.rank()
		self._max_chunk_elems = max_chunk_elems
		self._buffer = symm_mem.empty(_STAGING_SLOTS * max_chunk_elems, dtype=torch.bfloat16, device=device)
		self._handle = symm_mem.rendezvous(self._buffer, group.group_name)
		self._side_stream = torch.cuda.Stream()
	def fits(self, x, weight):
		rows = x.shape[0]
		return (x.dtype == torch.bfloat16 and rows % self._world_size == 0 and rows // self._world_size * weight.shape[0] <= self._max_chunk_elems)
	def matmul(self, x, weight):
		world, rank, handle = self._world_size, self._rank, self._handle
		chunk_rows = x.shape[0] // world
		shape = (chunk_rows, weight.shape[0])
		weight_t = weight.t()
		acc = x.new_empty(shape)
		arrived = [x.new_empty(shape) for _ in range(2)]
		own = x.new_empty(shape)
		local = [handle.get_buffer(rank, shape, x.dtype, slot * self._max_chunk_elems) for slot in range(_STAGING_SLOTS)]
		main_stream, pull_stream = torch.cuda.current_stream(), self._side_stream
		pull_stream.wait_stream(main_stream)
		pulled = []
		for step in range(1, world):
			dst = (rank - step) % world
			slot = step % _STAGING_SLOTS
			if step > _STAGING_SLOTS:
				main_stream.wait_event(pulled[step - _STAGING_SLOTS - 1])
			torch.mm(x[dst * chunk_rows : (dst + 1) * chunk_rows], weight_t, out=local[slot])
			handle.barrier(channel=slot, timeout_ms=BARRIER_TIMEOUT_MS)
			remote = handle.get_buffer((rank + step) % world, shape, x.dtype, slot * self._max_chunk_elems)
			with torch.cuda.stream(pull_stream):
				pull_stream.wait_stream(main_stream)
				if step > 3:
					_fold((acc, arrived[step % 2]), acc)
				(acc if step == 1 else arrived[step % 2]).copy_(remote)
				if step + _STAGING_SLOTS < world:
					handle.barrier(channel=slot, timeout_ms=BARRIER_TIMEOUT_MS)
				pulled.append(pull_stream.record_event())
		torch.mm(x[rank * chunk_rows : (rank + 1) * chunk_rows], weight_t, out=own)
		main_stream.wait_stream(pull_stream)
		out = x.new_empty(shape)
		_fold([acc] + [arrived[step % 2] for step in range(max(2, world - 2), world)] + [own], out)
		return out
@triton.jit(do_not_specialize=["shard_rows", "parity"])
def _swap_heads_kernel(x_ptr, mine_ptr, partner_ptr, shard_rows, parity, HEAD: tl.constexpr, BLOCK: tl.constexpr):
	program = tl.program_id(0)
	member = program // shard_rows
	row = program % shard_rows
	own_source = ((member * 2 + parity) * shard_rows + row) * HEAD
	partner_source = ((member * 2 + 1 - parity) * shard_rows + row) * HEAD
	destination = (program * 2 + parity) * HEAD
	for first in range(0, HEAD, BLOCK):
		offsets = first + tl.arange(0, BLOCK)
		mask = offsets < HEAD
		own = tl.load(x_ptr + own_source + offsets, mask=mask)
		partner = tl.load(x_ptr + partner_source + offsets, mask=mask)
		tl.store(mine_ptr + destination + offsets, own, mask=mask)
		tl.store(partner_ptr + destination + offsets, partner, mask=mask)
class TwoStageHeadMatmul:
	min_tokens = 4096
	def __init__(self, *, group, o_projs, max_rows, out_width, device):
		import torch.distributed._symmetric_memory as symm_mem
		world, rank = group.size(), group.rank()
		head_width = o_projs[0].weight.shape[1]
		self._group = group
		self._rank = rank
		self._world_size = world
		self._o_projs = o_projs
		self._slot_elems = max(max_rows * head_width, self.min_tokens * out_width)
		self._slots = symm_mem.empty(2 * self._slot_elems, dtype=torch.bfloat16, device=device)
		self._handle = symm_mem.rendezvous(self._slots, group.group_name)
		self._partner_slots = self._handle.get_buffer(rank ^ 1, self._slots.shape, torch.bfloat16)
		self._fold_sources = [self._handle.get_buffer((rank + step) % world, self._slots.shape, torch.bfloat16) for step in range(1, world + 1)]
		self._owner_slots = [self._fold_sources[(owner - rank - 1) % world] for owner in range(world)]
		self._layer_slot = {id(linear): index % 2 for index, linear in enumerate(o_projs)}
		parity_ranks = dist.get_process_group_ranks(group)[rank % 2 :: 2]
		self._pipeline = PipelinedMatmulReduceScatter(group=dist.new_group(parity_ranks, backend="gloo", use_local_synchronization=True), max_chunk_elems=max_rows // world * out_width, device=device)
		_swap_heads_kernel[(1,)](self._slots, self._slots, self._partner_slots, 1, rank % 2, HEAD=head_width, BLOCK=_BLOCK)
		one, half = self._slots[:_BLOCK], world // 2
		for summands in {2 + half - max(2, half - 2)} | ({2} if half > 4 else set()):
			_fold([one] * summands, one)
		_fold([one] * world, one, block=2048, num_warps=8)
		for linear in o_projs:
			linear.sp_two_stage_head_matmul = self
	@torch.no_grad()
	def adopt_pair_weights(self) -> None:
		half = self._rank % 2
		for linear in self._o_projs:
			width = linear.weight.shape[1]
			own = slice(half * width, (half + 1) * width)
			if linear.sp_pair_weight is None:
				pair = linear.weight.new_empty(linear.weight.shape[0], 2 * width)
				pair[:, own] = linear.weight
				linear.weight.data = pair[:, own]
				linear.sp_pair_weight = pair
			shards = [torch.empty_like(linear.weight) for _ in range(self._world_size)]
			dist.all_gather(shards, linear.weight.contiguous(), group=self._group)
			partner = slice((1 - half) * width, (2 - half) * width)
			linear.sp_pair_weight[:, partner] = shards[self._rank ^ 1]
	def fits(self, x, pair_weight):
		rows = x.shape[0]
		if not (x.dtype == torch.bfloat16 and rows % self._world_size == 0 and pair_weight.shape[1] == 2 * x.shape[1]):
			return False
		if rows < self.min_tokens:
			return 0 < rows * pair_weight.shape[0] <= self._slot_elems
		return (x.is_contiguous() and x.numel() <= self._slot_elems and self._pipeline.fits(x[: x.shape[0] // 2], pair_weight))
	def matmul(self, x, linear, exchange=None):
		offset = self._layer_slot[id(linear)] * self._slot_elems
		if linear is self._o_projs[0]:
			self._handle.barrier(channel=0, timeout_ms=BARRIER_TIMEOUT_MS)
		if x.shape[0] < self.min_tokens:
			return self._gemm_and_fold(x, linear.weight, offset)
		parity = self._rank % 2
		members = self._world_size // 2
		shard_rows, head = x.shape[0] // self._world_size, x.shape[1]
		mine = self._slots[offset : offset + members * shard_rows * 2 * head]
		partner = self._partner_slots[offset : offset + mine.numel()]
		if exchange is None:
			_swap_heads_kernel[(members * shard_rows,)](x, mine, partner, shard_rows, parity, HEAD=head, BLOCK=_BLOCK)
		else:
			exchange(out=mine, partner_out=partner, shard_rows=shard_rows, parity=parity)
		self._handle.barrier(channel=1, timeout_ms=BARRIER_TIMEOUT_MS)
		return self._pipeline.matmul(mine.view(-1, 2 * head), linear.sp_pair_weight)
	scatter_min_rows = 512
	def _gemm_and_fold(self, x, weight, offset):
		world, (rows, depth), width = self._world_size, x.shape, weight.shape[0]
		shard = rows // world * width
		bm, bn, bk = _SCATTER_BLOCK
		if rows >= self.scatter_min_rows and x.stride(1) == weight.stride(1) == 1 and width % bn == depth % bk == 0:
			from triton.tools.tensor_descriptor import TensorDescriptor
			programs = torch.cuda.get_device_properties(x.device).multi_processor_count
			_scatter_matmul_kernel[(min(triton.cdiv(rows, bm) * (width // bn), programs),)](TensorDescriptor(x, [rows, depth], [x.stride(0), 1], [bm, bk]), TensorDescriptor(weight, [width, depth], [weight.stride(0), 1], [bn, bk]), tuple(slots[offset:] for slots in self._owner_slots), self._rank, rows // world, N=width, K=depth, BM=bm, BN=bn, BK=bk, PROGRAMS=programs, num_stages=4, num_warps=8)
			self._handle.barrier(channel=0, timeout_ms=BARRIER_TIMEOUT_MS)
			summands = self._slots[offset : offset + rows * width].view(world, shard).unbind(0)
		else:
			torch.mm(x, weight.t(), out=self._slots[offset : offset + rows * width].view(rows, width))
			self._handle.barrier(channel=0, timeout_ms=BARRIER_TIMEOUT_MS)
			offset += self._rank * shard
			summands = [source[offset : offset + shard] for source in self._fold_sources]
		out = x.new_empty(rows // world, width)
		_fold(summands, out, block=2048, num_warps=8)
		return out
