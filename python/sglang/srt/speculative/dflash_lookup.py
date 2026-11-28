"""Prompt lookup for DFLASH: ``hist[req_pool_idx, p]`` is each request's token at ``p``, the whole prompt (cached
prefix included) once its prefill ends, then each verify row at ``[cur, cur + block)`` (only the accepted part
stays); rows keep their width and the target accepts by argmax, so the output is unchanged."""

import json
import logging
import threading

import torch

logger = logging.getLogger(__name__)


class DFlashLookup:
    def __init__(self, n: int, block_size: int, device):
        self.n, self.apply, self.hist = abs(n), n > 0, None
        self.ar = torch.arange(block_size, device=device)
        self.back = torch.arange(self.n - 1, -1, -1, device=device)
        self.kernel = None
        if torch.device(device).type == "cuda":  # built off the startup path; the torch ops serve until then
            threading.Thread(target=self._build_kernel, daemon=True).start()

    def _build_kernel(self) -> None:
        try:
            from sglang.kernels.ops.speculative.dflash_lookup import build

            self.kernel = build()
        except Exception:
            logger.exception("DFLASH lookup: no JIT kernel, using the torch ops")

    def register(self, batch, req_to_token: torch.Tensor) -> None:
        """Extend: copy the tokens of every request whose prefill ends in this batch."""
        if self.hist is None:  # one row per req_to_token row, allocated on first use
            self.hist = torch.zeros_like(req_to_token, dtype=torch.int32)
            width = req_to_token.shape[1]
            self.ends = torch.arange(self.n - 1, width, device=req_to_token.device)
        for req, pre, ext in zip(batch.reqs, batch.prefix_lens, batch.extend_lens):
            # array("q"): the prompt, plus the output of a retracted request.
            ids = req.full_untruncated_fill_ids
            if pre + ext == len(ids) > 0:
                pin = self.hist.is_cuda
                host = torch.empty(len(ids), dtype=torch.int32, device="cpu", pin_memory=pin)
                host.copy_(torch.frombuffer(ids, dtype=torch.int64))
                self.hist[req.kv.req_pool_idx, : len(ids)].copy_(host, non_blocking=pin)

    def propose(self, *, tokens, rows, cur, greedy: bool):
        """Device ops only: ``tokens`` [bs, block] = [bonus, DFlash draft] at ``cur``, rewritten on a hit if greedy."""
        if self.hist is None:
            return None
        h, n = self.hist, self.n
        if self.kernel is not None and tokens.is_cuda and tokens.dtype == torch.int64 and tokens.is_contiguous():
            rows, cur = rows.long().contiguous(), cur.long().contiguous()
            out = [] if self.apply else [cur.new_full((len(cur), 1), -1), h.new_zeros((len(cur), tokens.shape[1] - 1))]
            self.kernel(h, tokens, rows, cur, n, bool(self.apply and greedy), out)
            return None if self.apply else (cur[:, None], tokens, *out)
        rows, cur = rows.long()[:, None], cur.long()[:, None]
        pos = cur + self.ar
        h[rows, pos] = tokens.int()
        key = h[rows, pos[:, :1] - self.back]  # tokens [cur - n + 1, cur]
        eq = h[rows[:, 0]].unfold(1, n, 1) == key[:, None]
        half = eq[..., n // 2 :].all(-1) & (self.ends < cur)
        full = half & eq[..., : n // 2].all(-1)
        whole = full.any(1, keepdim=True)
        # e: ends of earlier occurrences of the last n tokens, else of the last n - n // 2.
        e = torch.where(torch.where(whole, full, half), self.ends, -1)
        q = e.amax(1, keepdim=True)
        qs = torch.stack((q, torch.where(e < q, e, -1).amax(1, keepdim=True)), 1)
        # cont [bs, 2, block - 1]: after the two most recent, unrolled with period cur - q past cur.
        cont = h[rows[:, None], qs + 1 + self.ar[:-1] % (cur[:, None] - qs).clamp(min=1)]
        copy = cont[:, 0]
        # Two must agree on 5 tokens (offline replay: 3 to 7 score within 1%); a lone one needs all n.
        use = torch.where(qs[:, 1] >= 0, (copy[:, :5] == cont[:, 1, :5]).all(-1, keepdim=True), whole)
        if not self.apply:
            return cur, tokens, torch.where(use, q, -1), copy
        if greedy:
            tokens[:, 1:] = torch.where(use, copy, tokens[:, 1:])
            h[rows, pos] = tokens.int()
        return None

    def log(self, state, reqs, accept_len) -> None:
        """Shadow mode, after accept: one line per request (host sync)."""
        cur, row, q, copy, correct = (t.tolist() for t in (*state, accept_len))
        for i, req in enumerate(reqs):
            line = dict(
                rid=req.rid,
                cur=cur[i][0],
                correct=correct[i],
                row=row[i],
                q=q[i][0],
                copy=copy[i],
            )
            logger.info("DFLASH_LOOKUP %s", json.dumps(line))
