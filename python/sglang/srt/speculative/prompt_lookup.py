"""Prompt-lookup drafts beside DFlash's."""

from array import array

import numpy as np
import torch

from sglang.kernels.ops.speculative import prompt_lookup as lookup_ops

NMIN = 5
TILE = 2048
CTAS_PER_SM = 4


def _ids_view(ids, n: int) -> np.ndarray:
    if isinstance(ids, array) and ids.itemsize == 8:
        return np.frombuffer(ids, dtype=np.int64, count=n)
    if isinstance(ids, np.ndarray):
        return ids[:n]
    return np.asarray(ids[:n], dtype=np.int64)


class LookupDrafter:
    def __init__(self, req_to_token: torch.Tensor, vocab_size: int, device):
        rows, width = req_to_token.shape
        width = min(int(width), (1 << 24) - 1)
        self.width = width
        self.vocab = int(vocab_size)
        self.nmin = NMIN
        self.hist = torch.zeros((rows, width), dtype=torch.int32, device=device)
        self.key = torch.zeros((rows,), dtype=torch.int32, device=device)
        self.cnt = torch.zeros((rows,), dtype=torch.int32, device=device)
        self.hit = torch.zeros((rows,), dtype=torch.int32, device=device)
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.max_grid = (width + TILE - 1) // TILE
        self.ext = lookup_ops.kernels()

    def fill_extend(
        self, reqs, prefix_lens, extend_lens, next_token_ids: torch.Tensor
    ) -> None:
        nreq = len(reqs)
        if nreq == 0 or next_token_ids is None or int(next_token_ids.shape[0]) != nreq:
            return
        rows = []
        for req, pre, ext in zip(reqs, prefix_lens, extend_lens):
            kv = getattr(req, "kv", None)
            slot = None if kv is None else kv.req_pool_idx
            ids = req.full_untruncated_fill_ids
            if slot is None or ids is None:
                rows.append(None)
                continue
            end = int(pre) + int(ext)
            rows.append((int(slot), min(end, len(ids)), end, ids))
        live = [r for r in rows if r is not None]
        if not live:
            return
        ntok = sum(r[1] for r in live)
        buf = torch.empty((ntok + 4 * nreq,), dtype=torch.int32, pin_memory=True)
        b = buf.numpy()
        off = 0
        for r, row in enumerate(rows):
            if row is None:
                (
                    b[ntok + r],
                    b[ntok + nreq + r],
                    b[ntok + 2 * nreq + r],
                    b[ntok + 3 * nreq + r],
                ) = 0, 0, 0, -1
                continue
            slot, n, end, ids = row
            b[off : off + n] = _ids_view(ids, n)
            (
                b[ntok + r],
                b[ntok + nreq + r],
                b[ntok + 2 * nreq + r],
                b[ntok + 3 * nreq + r],
            ) = slot, off, n, end
            off += n
        dev = buf.to(self.hist.device, non_blocking=True)
        self.ext.hist_fill(
            self.hist, dev, ntok, nreq, next_token_ids.to(torch.int64).contiguous()
        )

    def draft(
        self,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> None:
        bs = int(draft_tokens.shape[0])
        if bs == 0:
            return
        grid = max(1, min(self.max_grid, (CTAS_PER_SM * self.sms) // bs))
        self.ext.prompt_lookup(
            self.hist,
            _i64(req_pool_indices),
            _i64(seq_lens),
            draft_tokens,
            self.key,
            self.cnt,
            self.hit,
            grid,
            self.nmin,
            self.vocab,
        )

    def append(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        if int(out_tokens.shape[0]) == 0:
            return
        out = (
            out_tokens
            if out_tokens.dtype == torch.int64 and out_tokens.stride(1) == 1
            else out_tokens.to(torch.int64).contiguous()
        )
        commit = (
            commit_lens
            if commit_lens.dtype == torch.int32 and commit_lens.is_contiguous()
            else commit_lens.to(torch.int32).contiguous()
        )
        self.ext.hist_append(
            self.hist, _i64(req_pool_indices), _i64(seq_lens), out, commit
        )


def _i64(t: torch.Tensor) -> torch.Tensor:
    t = t.reshape(-1)
    return (
        t
        if t.dtype == torch.int64 and t.is_contiguous()
        else t.to(torch.int64).contiguous()
    )
