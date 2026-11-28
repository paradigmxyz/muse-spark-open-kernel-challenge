"""dflash_ngram propose / commit (Triton) vs a Python n-gram lookup; exact."""

import torch

from sglang.srt.speculative.dflash_ngram import MAX_MATCH, MIN_MATCH, DFlashNgramDrafter
from sglang.test.kernels.muse_spark_sm90 import requires_sm90


def followers(seq):
    text = "".join(map(str, seq))
    for n in range(MAX_MATCH, MIN_MATCH - 1, -1):
        start = text.rfind(text[-n:], 0, len(text) - 1)
        if start >= 0:
            return (seq[start + n :] * 16)[:15]


@requires_sm90()
def test_propose_commit():
    torch.manual_seed(0)
    ngram = DFlashNgramDrafter(num_slots=4, max_len=5000, block_size=16, device="cuda")
    hist = ngram.history.random_(0, 4).tolist()
    slots, lens = torch.tensor([[3, 2, 1, 0], [9, 40, 3000, 4991]]).cuda()
    draft = torch.randint(0, 4, (4, 16)).cuda()
    want = draft.tolist()
    for row, h, last in zip(want, hist[::-1], lens.tolist()):
        row[1:] = followers(h[:last] + row[:1]) or row[1:]
        h[last : last + 1 + last % 16] = row[:1] + row[: last % 16]
    ngram.propose(draft, slots, lens)
    assert draft.tolist() == want
    ngram.commit(draft, draft, (lens % 16).int(), slots, lens)
    assert ngram.history.tolist() == [h[:5000] for h in hist]
