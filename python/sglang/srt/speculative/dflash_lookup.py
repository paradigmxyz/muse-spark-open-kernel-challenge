from typing import Callable, Optional, Sequence
import torch
import triton
import triton.language as tl
from sglang.srt.layers.muse_spark_opt.component import Component
ENABLED = True
MAX_MATCH = 8
MIN_MATCH = 3
AGREE_MIN_MATCH = 0
SPLICE_HEAD = 0
WITH_SELECTOR = False
SCAN_BLOCK = 1024
SCAN_TILES = 2
SCAN_WARPS = 4
POS_BITS = 18
@triton.jit
def _scan_kernel(
    history_ptr,
    history_stride,
    slots_ptr,
    seq_lens_ptr,
    draft_ptr,
    draft_stride,
    scan_keys_ptr,
    scan_keys_stride,
    MAX_MATCH: tl.constexpr,
    FLOOR: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
    SCAN_TILES: tl.constexpr,
    POS_BITS: tl.constexpr,
):
    i = tl.program_id(0)
    split = tl.program_id(1)
    row = history_ptr + tl.load(slots_ptr + i).to(tl.int64) * history_stride
    n = tl.load(seq_lens_ptr + i).to(tl.int32)
    bonus_token = tl.load(draft_ptr + i * draft_stride)
    best = tl.full((), -1, tl.int32)
    for tile in tl.static_range(SCAN_TILES):
        p = (split * SCAN_TILES + tile) * SCAN_BLOCK + tl.arange(0, SCAN_BLOCK)
        run = p < n
        length = tl.zeros([SCAN_BLOCK], tl.int32)
        for k in tl.static_range(MAX_MATCH):
            q = p - k
            tok = tl.load(row + q, mask=(p < n) & (q >= 0), other=-1)
            if k == 0:
                want = bonus_token
            else:
                want = tl.load(row + (n - k), mask=(n - k) >= 0, other=-2)
            run = run & (q >= 0) & (tok == want)
            length += run.to(tl.int32)
        key = tl.where(length >= FLOOR, (length << POS_BITS) | p, -1)
        best = tl.maximum(best, tl.max(key, axis=0))
    tl.store(scan_keys_ptr + i * scan_keys_stride + split, best)
@triton.jit
def _apply_kernel(
    history_ptr,
    history_stride,
    slots_ptr,
    seq_lens_ptr,
    draft_ptr,
    draft_stride,
    use_lookup,
    scan_keys_ptr,
    scan_keys_stride,
    cand_ptr,
    cand_stride,
    cand_len_ptr,
    taken_ptr,
    BLOCK_SIZE: tl.constexpr,
    MIN_MATCH: tl.constexpr,
    AGREE_MIN: tl.constexpr,
    SPLICE_HEAD: tl.constexpr,
    RECORD: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
    POS_BITS: tl.constexpr,
):
    i = tl.program_id(0)
    row = history_ptr + tl.load(slots_ptr + i).to(tl.int64) * history_stride
    n = tl.load(seq_lens_ptr + i).to(tl.int32)
    j = tl.arange(0, BLOCK_SIZE)
    draft_row = tl.load(draft_ptr + i * draft_stride + j)
    bonus_token = tl.sum(tl.where(j == 0, draft_row, 0), axis=0)
    best = tl.full((), -1, tl.int32)
    if use_lookup != 0:
        splits = tl.arange(0, SPLITS_PAD)
        keys = tl.load(scan_keys_ptr + i * scan_keys_stride + splits, mask=splits < NUM_SPLITS, other=-1)
        best = tl.max(keys, axis=0)
    best_len = tl.where(best >= 0, best >> POS_BITS, 0)
    src = (best & ((1 << POS_BITS) - 1)) + j
    looked = tl.load(row + src, mask=src < n, other=0)
    looked = tl.where(src == n, bonus_token, looked)
    known = (best >= 0) & (j >= 1) & (src <= n)
    agree = tl.sum(tl.where(known & (j == 1) & (looked == draft_row), 1, 0), axis=0) > 0
    take = known & (best_len >= tl.where(agree, AGREE_MIN, MIN_MATCH))
    if SPLICE_HEAD > 0:
        take = take & (agree | (j > SPLICE_HEAD))
    if RECORD:
        tl.store(cand_ptr + i * cand_stride + j, tl.where(known, looked, -1).to(tl.int64), mask=j >= 1)
        tl.store(cand_len_ptr + i, best_len)
        tl.store(taken_ptr + i, tl.max(take.to(tl.int32), axis=0))
    out = tl.where(take, looked, draft_row)
    tl.store(draft_ptr + i * draft_stride + j, out, mask=j >= 1)
    tl.store(row + n + j, out.to(tl.int32))
def lookup_reference(
    *,
    history: torch.Tensor,
    slots: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    use_lookup: bool,
    cand_tokens: Optional[torch.Tensor] = None,
    cand_len: Optional[torch.Tensor] = None,
    taken: Optional[torch.Tensor] = None,
) -> None:
    block_size = draft_tokens.shape[1]
    for i in range(draft_tokens.shape[0]):
        row = history[int(slots[i])]
        n = int(seq_lens[i])
        seq = row[:n].tolist() + [int(draft_tokens[i, 0])]
        best_len, best_p = 0, -1
        if use_lookup:
            for p in range(n):
                length = 0
                while length < MAX_MATCH and p - length >= 0 and seq[p - length] == seq[n - length]:
                    length += 1
                if length >= 1 and (length, p) > (best_len, best_p):
                    best_len, best_p = length, p
        if cand_tokens is not None:
            cand_len[i] = best_len
            for jj in range(1, block_size):
                known = best_p >= 0 and best_p + jj <= n
                cand_tokens[i, jj] = seq[best_p + jj] if known else -1
        agree = best_len >= 1 and best_p + 1 <= n and seq[best_p + 1] == int(draft_tokens[i, 1])
        took = False
        if best_len >= (agree_min() if agree else MIN_MATCH):
            for jj in range(1, block_size):
                if best_p + jj <= n and (agree or jj > SPLICE_HEAD):
                    draft_tokens[i, jj] = seq[best_p + jj]
                    took = True
        if taken is not None:
            taken[i] = int(took)
        row[n : n + block_size] = draft_tokens[i].to(row.dtype)
def agree_min() -> int:
    return AGREE_MIN_MATCH or MIN_MATCH
def _num_splits(width: int) -> int:
    return -(-width // (SCAN_BLOCK * SCAN_TILES))
def _launch(
    *,
    history: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    use_lookup: bool,
    cand: Optional[torch.Tensor] = None,
    cand_len: Optional[torch.Tensor] = None,
    taken: Optional[torch.Tensor] = None,
    scan_keys: Optional[torch.Tensor] = None,
) -> None:
    record = cand is not None
    bs = draft_tokens.shape[0]
    num_splits = _num_splits(history.shape[1])
    if scan_keys is None:
        scan_keys = torch.empty((bs, num_splits), dtype=torch.int32, device=history.device)
    assert scan_keys.shape[0] >= bs and scan_keys.shape[1] == num_splits
    if use_lookup:
        _scan_kernel[(bs, num_splits)](
            history,
            history.stride(0),
            req_pool_indices,
            seq_lens,
            draft_tokens,
            draft_tokens.stride(0),
            scan_keys,
            scan_keys.stride(0),
            MAX_MATCH=MAX_MATCH,
            FLOOR=1 if record else min(MIN_MATCH, agree_min()),
            SCAN_BLOCK=SCAN_BLOCK,
            SCAN_TILES=SCAN_TILES,
            POS_BITS=POS_BITS,
            num_warps=SCAN_WARPS,
        )
    _apply_kernel[(bs,)](
        history,
        history.stride(0),
        req_pool_indices,
        seq_lens,
        draft_tokens,
        draft_tokens.stride(0),
        int(use_lookup),
        scan_keys,
        scan_keys.stride(0),
        cand if record else draft_tokens,
        cand.stride(0) if record else 0,
        cand_len if record else seq_lens,
        taken if record else seq_lens,
        BLOCK_SIZE=draft_tokens.shape[1],
        MIN_MATCH=MIN_MATCH,
        AGREE_MIN=agree_min(),
        SPLICE_HEAD=SPLICE_HEAD,
        RECORD=record,
        NUM_SPLITS=num_splits,
        SPLITS_PAD=1 << max(1, (num_splits - 1).bit_length()),
        POS_BITS=POS_BITS,
    )
def _keep_dflash_drafts(**_) -> None:
    pass
_SELF_TEST_VOCAB = 6
_SELF_TEST_LENGTHS = (50, 300, 1500, 5000, 12000)
def _self_test(run, *, device, block_size: int, max_len: int) -> None:
    split_edge = SCAN_BLOCK * SCAN_TILES
    lengths = [min(length, max_len) for length in _SELF_TEST_LENGTHS + (split_edge, split_edge + 1)]
    num_slots = len(lengths) + 1
    history = torch.randint(_SELF_TEST_VOCAB, (num_slots, max_len + block_size), dtype=torch.int32)
    seq_lens = torch.tensor(lengths, dtype=torch.int64)
    slots = torch.randperm(num_slots)[: len(lengths)].to(torch.int64)
    for use_lookup in (True, False):
        draft_tokens = torch.randint(_SELF_TEST_VOCAB, (len(lengths), block_size), dtype=torch.int64)
        want_history, want_drafts = history.clone(), draft_tokens.clone()
        lookup_reference(
            history=want_history,
            slots=slots,
            seq_lens=seq_lens,
            draft_tokens=want_drafts,
            use_lookup=use_lookup,
        )
        got_history, got_drafts = history.to(device), draft_tokens.to(device)
        run(
            history=got_history,
            req_pool_indices=slots.to(device),
            seq_lens=seq_lens.to(device),
            draft_tokens=got_drafts,
            use_lookup=use_lookup,
        )
        if not torch.equal(got_drafts.cpu(), want_drafts):
            raise AssertionError(f"lookup draft tokens differ from the reference (use_lookup={use_lookup})")
        if not torch.equal(got_history.cpu(), want_history):
            raise AssertionError(f"lookup history differs from the reference (use_lookup={use_lookup})")
COMPONENT = Component(
    name="dflash_lookup",
    enabled=ENABLED,
    build=lambda: _launch,
    self_test=_self_test,
    rank_local_fallback=False,
)
class DflashPromptLookup:
    def __init__(self, *, num_slots: int, max_len: int, block_size: int, device):
        self.block_size = block_size
        COMPONENT.load(device=device, block_size=block_size, max_len=max_len)
        self.history = (
            torch.zeros((num_slots, max_len + block_size), dtype=torch.int32, device=device)
            if COMPONENT.active
            else None
        )
        self._scan_keys = (
            torch.empty((num_slots, _num_splits(max_len + block_size)), dtype=torch.int32, device=device)
            if COMPONENT.active
            else None
        )
        record = COMPONENT.active
        self._cand = torch.full((num_slots, block_size), -1, dtype=torch.int64, device=device) if record else None
        self._cand_len = torch.zeros(num_slots, dtype=torch.int32, device=device) if record else None
        self._taken = torch.zeros(num_slots, dtype=torch.int32, device=device) if record else None
        self._slot_owner: list = [None] * num_slots
    def record_extend(
        self,
        *,
        reqs: Sequence,
        input_ids: torch.Tensor,
        prefix_lens: Sequence[int],
        extend_lens: Sequence[int],
    ) -> None:
        if not COMPONENT.active:
            return
        offset = 0
        for req, prefix_len, extend_len in zip(reqs, prefix_lens, extend_lens):
            slot = req.kv.req_pool_idx
            if self._slot_owner[slot] != req.rid and prefix_len > 0:
                self._fill_prefix(slot=slot, ids=req.origin_input_ids, prefix_len=prefix_len)
            self._slot_owner[slot] = req.rid
            self.history[slot, prefix_len : prefix_len + extend_len].copy_(
                input_ids[offset : offset + extend_len]
            )
            offset += extend_len
    def _fill_prefix(self, *, slot: int, ids, prefix_len: int) -> None:
        host = torch.frombuffer(ids, dtype=torch.int64)[:prefix_len]
        if not self.history.is_cuda:
            self.history[slot, : host.numel()].copy_(host)
            return
        staged = torch.empty(host.numel(), dtype=torch.int32, pin_memory=True)
        staged.copy_(host)
        self.history[slot, : host.numel()].copy_(staged, non_blocking=True)
    def propose(
        self,
        *,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        use_lookup: bool,
    ) -> None:
        if not COMPONENT.active or draft_tokens.shape[0] == 0:
            return
        COMPONENT.call(
            _keep_dflash_drafts,
            history=self.history,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            draft_tokens=draft_tokens,
            use_lookup=use_lookup,
            cand=self._cand,
            cand_len=self._cand_len,
            taken=self._taken,
            scan_keys=self._scan_keys,
        )
    def chosen_rows(self, bs: int) -> Optional[torch.Tensor]:
        return None if self._taken is None else self._taken[:bs] > 0
