"""N-gram lookup drafter."""
from typing import List
import torch
import triton
import triton.language as tl
@triton.jit
def _scan_kernel(ids_ptr, lens_ptr, pool_ptr, draft_ptr, best_ptr, ids_stride, draft_stride, num_rows, MATCH: tl.constexpr, MAX_MATCH: tl.constexpr, DRAFT: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    s = tl.program_id(1)
    p = tl.load(pool_ptr + r).to(tl.int64)
    if (p >= 0) & (p < num_rows):
        n = tl.load(lens_ptr + p)
        if n >= MATCH - 1 + DRAFT + 1:
            last = n - 1 - DRAFT
            span = tl.cdiv(last + 2 - MATCH, SPLITS)
            lo = (MATCH - 1) + s * span
            hi = tl.minimum(last + 1, lo + span)
            if lo < hi:
                row = ids_ptr + p * ids_stride
                anchor = tl.load(draft_ptr + r * draft_stride).to(tl.int32)
                best = -1
                for start in range(lo, hi, BLOCK):
                    j = start + tl.arange(0, BLOCK)
                    ok = (j < hi) & (tl.load(row + j, mask=j < hi, other=-1) == anchor)
                    for k in tl.static_range(1, MATCH):
                        ok = ok & (tl.load(row + j - k, mask=ok, other=-1) == tl.load(row + n - k))
                    mlen = tl.where(ok, MATCH, 0)
                    ext = ok
                    for k in tl.static_range(MATCH, MAX_MATCH):
                        valid = ext & (j >= k) & (n >= k + 1)
                        ext = valid & (tl.load(row + j - k, mask=valid, other=-1) == tl.load(row + n - k, mask=n >= k + 1, other=-2))
                        mlen = tl.where(ext, k + 1, mlen)
                    best = tl.maximum(best, tl.max(tl.where(ok, (mlen << 24) | j, -1), axis=0))
                if best >= 0:
                    tl.atomic_max(best_ptr + r, best)
@triton.jit
def _gather_kernel(ids_ptr, pool_ptr, draft_ptr, best_ptr, hits_ptr, ids_stride, draft_stride, num_rows, AGREE: tl.constexpr, DRAFT: tl.constexpr, WIDTH: tl.constexpr):
    r = tl.program_id(0)
    val = tl.load(best_ptr + r)
    tl.store(best_ptr + r, -1)
    hit = val >= 0
    if hit:
        p = tl.load(pool_ptr + r).to(tl.int64)
        hit = (p >= 0) & (p < num_rows)
        if hit:
            j = val & 0xFFFFFF
            row = ids_ptr + p * ids_stride
            hit = (val >> 24) >= 6
            if AGREE:
                hit = hit | (tl.load(row + j + 1).to(draft_ptr.dtype.element_ty) == tl.load(draft_ptr + r * draft_stride + 1))
            if hit:
                t = tl.arange(0, WIDTH)
                tl.store(draft_ptr + r * draft_stride + 1 + t, tl.load(row + j + 1 + t, mask=t < DRAFT).to(draft_ptr.dtype.element_ty), mask=t < DRAFT)
    tl.store(hits_ptr + r, hit)
@triton.jit
def _append_kernel(ids_ptr, lens_ptr, pool_ptr, block_ptr, accept_ptr, ids_stride, block_stride, num_rows, cap, WIDTH: tl.constexpr):
    r = tl.program_id(0)
    p = tl.load(pool_ptr + r).to(tl.int64)
    if (p >= 0) & (p < num_rows):
        n = tl.load(lens_ptr + p)
        if n >= 0:
            count = tl.load(accept_ptr + r) + 1
            ok = n + count <= cap
            if ok:
                t = tl.arange(0, WIDTH)
                tl.store(ids_ptr + p * ids_stride + n + t, tl.load(block_ptr + r * block_stride + t, mask=t < count).to(tl.int32), mask=t < count)
            tl.store(lens_ptr + p, tl.where(ok, n + count, -1))
class PromptLookup:
    """N-gram drafter."""
    def __init__(self, rows: int, cap: int, match: int, block_size: int, device):
        if cap > (1 << 24) or match > 127:
            raise ValueError("PromptLookup packing overflow")
        self.ids = torch.zeros((rows, cap), dtype=torch.int32, device=device)
        self.lens = torch.zeros((rows,), dtype=torch.int32, device=device)
        self.best = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.hits = torch.zeros((rows,), dtype=torch.bool, device=device)
        self.cap, self.match, self.block_size = cap, match, block_size
        self._loaded = {}
        self._stage = torch.empty((rows, cap), dtype=torch.int32, pin_memory=True)
    def load(self, reqs: List) -> None:
        """Load token ids."""
        for req in reqs:
            row, fill = req.kv.req_pool_idx, req.get_fill_ids()
            count = len(fill)
            if count > self.cap:
                self.lens[row].fill_(-1)
                self._loaded.pop(row, None)
                continue
            prev = self._loaded.get(row)
            start = prev[1] if (prev is not None and prev[0] is req and prev[1] <= count and getattr(req, "prefix_len", 0) >= prev[1]) else 0
            if count > start:
                buf = self._stage[row, start:count]
                buf.copy_(torch.frombuffer(fill, dtype=torch.int64)[start:count])
                self.ids[row, start:count].copy_(buf, non_blocking=True)
            self.lens[row].fill_(count)
            self._loaded[row] = (req, count)
    def draft(self, pool_indices: torch.Tensor, block: torch.Tensor, agree: bool = True) -> torch.Tensor:
        """Draft on hits."""
        rows = block.shape[0]
        hits = self.hits[:rows]
        if rows:
            nr = self.ids.shape[0]
            _scan_kernel[(rows, 32)](self.ids, self.lens, pool_indices, block, self.best, self.ids.stride(0), block.stride(0), nr,
                                     MATCH=self.match, MAX_MATCH=max(self.match, 16), DRAFT=self.block_size - 1, SPLITS=32, BLOCK=1024)
            _gather_kernel[(rows,)](self.ids, pool_indices, block, self.best, hits, self.ids.stride(0), block.stride(0), nr,
                                    AGREE=agree, DRAFT=self.block_size - 1, WIDTH=triton.next_power_of_2(self.block_size))
        return hits
    @staticmethod
    def point_mass(hits: torch.Tensor, block: torch.Tensor, candidate_ids: torch.Tensor, q_rows: torch.Tensor):
        """Point-mass q on hits."""
        tokens = block[:, 1:, None].to(candidate_ids.dtype).expand_as(candidate_ids)
        hit = hits[:, None, None]
        return torch.where(hit, tokens, candidate_ids), torch.where(hit, torch.ones_like(q_rows), q_rows)
    def commit(self, pool_indices: torch.Tensor, block: torch.Tensor, accept_len: torch.Tensor) -> None:
        """Append accepted tokens."""
        rows = block.shape[0]
        if rows:
            _append_kernel[(rows,)](self.ids, self.lens, pool_indices, block, accept_len, self.ids.stride(0), block.stride(0), self.ids.shape[0], self.cap,
                                    WIDTH=triton.next_power_of_2(self.block_size))
