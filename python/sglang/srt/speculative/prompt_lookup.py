import functools
from typing import Dict, List, Optional, Tuple
import msgspec
import torch
from sglang.srt.utils import async_h2d
_MAX_MATCH_LEN = 32
_MAX_SEARCH_TOKENS = 1 << 17
class PromptLookupDrafter:
	def __init__(self, *, num_draft_tokens, min_match_len, device):
		from sglang.kernels.ops.speculative import prompt_lookup as kernels
		self._kernels = kernels
		self.num_draft_tokens = int(num_draft_tokens)
		self.min_match_len = int(min_match_len)
		self.device = device
		self._token_table: Optional[torch.Tensor] = None
		self._draft_buf: Optional[torch.Tensor] = None
		self._best_buf: Optional[torch.Tensor] = None
		self.copy_stream = torch.cuda.Stream(device=device)
	def record(self, *, cache_loc, tokens, num_kv_slots):
		if cache_loc.numel() == 0:
			return
		size = int(num_kv_slots) + 1
		if self._token_table is None or self._token_table.shape[0] < size:
			self._token_table = torch.full((size,), -1, dtype=torch.int32, device=self.device)
		self._kernels.prompt_lookup_record(token_table=self._token_table, cache_loc=cache_loc.reshape(-1), tokens=tokens.reshape(-1))
	def propose(self, *, req_to_token, req_pool_indices, seq_lens, bonus_tokens):
		if self._token_table is None:
			return None
		bs = int(seq_lens.shape[0])
		if self._draft_buf is None or self._draft_buf.shape[0] < bs:
			cap = max(bs, 2 * (0 if self._draft_buf is None else self._draft_buf.shape[0]))
			self._draft_buf = torch.empty((cap, self.num_draft_tokens), dtype=torch.int64, device=self.device)
			self._best_buf = torch.empty((cap, 2 * self._kernels.SEARCH_PROGRAMS), dtype=torch.int64, device=self.device)
		draft = self._draft_buf[:bs]
		match_len, agree_len = torch.empty((2, bs), dtype=torch.int32, device=self.device)
		self._kernels.prompt_lookup_draft(token_table=self._token_table, req_to_token=req_to_token, req_pool_indices=req_pool_indices, seq_lens=seq_lens, bonus_tokens=bonus_tokens, num_draft=self.num_draft_tokens, max_match=_MAX_MATCH_LEN, min_match=self.min_match_len, max_search=_MAX_SEARCH_TOKENS, draft_out=draft, match_len_out=match_len, agree_len_out=agree_len, best_buf=self._best_buf[:bs])
		return draft, match_len, agree_len
class HostMatchLens:
	def __init__(self, match_len, agree_len, seq_lens, stream):
		self._host = torch.empty((3,) + tuple(match_len.shape), dtype=torch.int32, pin_memory=True)
		stream.wait_stream(torch.cuda.current_stream())
		with torch.cuda.stream(stream):
			for host, lens in zip(self._host, (match_len, agree_len, seq_lens)):
				lens.record_stream(stream)
				host.copy_(lens, non_blocking=True)
			self._event = torch.cuda.Event()
			self._event.record()
	def get(self):
		self._event.synchronize()
		return self._host.tolist()
CHAIN_MAX_BLOCKS = 6
CHAIN_TAIL_BLOCKS = 3
def get_dflash_alloc_reserve_per_decode():
	from sglang.srt.mem_cache.allocation_sizing import get_alloc_len_per_decode
	return 2 * CHAIN_MAX_BLOCKS * get_alloc_len_per_decode()
def chain_blocks(match_lens, agree_lens, *, min_match, block, spare_rows, fits):
	out: Dict[int, int] = {}
	order = [i for i in sorted(range(len(match_lens)), key=lambda i: -match_lens[i]) if match_lens[i] >= min_match]
	for agreed in (False, True):
		for i in order:
			k = CHAIN_TAIL_BLOCKS if match_lens[i] >= block else 2
			k = max(k, min(agree_lens[i] // block + 1, CHAIN_MAX_BLOCKS)) if agreed else k
			have = out.get(i, 1)
			while k > have and (k - have > spare_rows or not fits(i, k)):
				k -= 1
			if k > have:
				out[i] = k
				spare_rows -= k - have
	return out
class ChainedVerifyLayout(msgspec.Struct, frozen=True):
	row_req_cpu: List[int]
	row_block_cpu: torch.Tensor
	num_blocks: int
	row_req: torch.Tensor
	row_flat: torch.Tensor
	chain_rows: torch.Tensor
	num_request_blocks: torch.Tensor
@functools.lru_cache(maxsize=256)
def chained_layout(bs, blocks, device):
	counts = [1] * bs
	for i, k in blocks:
		counts[i] = k
	num_blocks = max(counts)
	row_req, row_block, chain_rows = [], [], []
	for i, k in enumerate(counts):
		first = len(row_req)
		row_req += [i] * k
		row_block += list(range(k))
		chain_rows += [first + min(b, k - 1) for b in range(num_blocks)]
	rows = len(row_req)
	packed = async_h2d(row_req + [i * CHAIN_MAX_BLOCKS + b for i, b in zip(row_req, row_block)] + chain_rows + counts, dtype=torch.int64, device=device)
	return ChainedVerifyLayout(row_req_cpu=row_req, row_block_cpu=torch.tensor(row_block, dtype=torch.int64), num_blocks=num_blocks, row_req=packed[:rows], row_flat=packed[rows : 2 * rows], chain_rows=packed[2 * rows : 2 * rows + bs * num_blocks], num_request_blocks=packed[2 * rows + bs * num_blocks :])
