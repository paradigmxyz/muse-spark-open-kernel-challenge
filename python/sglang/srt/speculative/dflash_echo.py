"""Prompt lookup (stock path `plookup`): DFlash rows 1.. from a request's own ids after the latest earlier match of
its last M seen tokens."""
import itertools
import logging

import numpy as np
import torch

from sglang.srt.layers.muse_sm90.common import stock_path

# M: tokens matched; N: cursor length; H: prompt tail searched; T: new tokens before a search is retried.
# A cursor: [anchor position, its token, the N tokens after the match]; Z: none (anchor never reached).
# K: match offsets. CNT: steps, cursors summed, tree picks written, uploaded serials, (anchors, rows), offsets.
M, N, H, T = 12, 128, 1 << 15, 4
K, Z, CNT, SER = np.arange(M - 1, -1, -1), np.zeros(N + 2, np.int64), [0, 0, False, None, None, None], itertools.count(1)
Z[0] = 1 << 40


def last(x, key):
    c = np.flatnonzero((x[M - 1:] == key[-1]) & (x[M - 2:-1] == key[-2])) + M - 1
    c = c[(x[c[:, None] - K] == key).all(1)]
    return c[-1] if len(c) else -1


def host(r, s, o, P, end):
    a, w = s[0], s[1]
    if a >= 0:
        lo = max(a, s[3]) + 1
        if end - a > N or (w[lo - a + 1:end + 2 - a] != o[lo - P:]).any():
            a = -1
        elif a + N - end > 23:
            return a, w
    if len(o) < M or a < 0 and end - s[3] < T:
        return -1, Z
    b, k = o[:-1].tobytes(), o[-M:].tobytes()
    e = b.rfind(k)
    while e > 0 and e % 8:  # whole tokens only
        e = b.rfind(k, 0, e + 8 * M - 1)
    if e >= 0:
        w = o[e // 8 + M:]
    else:
        if s[2] is None:
            s[2] = np.asarray(r.origin_input_ids[-H:], np.int64).astype(np.int32)
        e = last(s[2], o[-M:])
        if e < 0:
            return -1, Z
        w = np.concatenate((s[2][e + 1:e + 1 + N], o))
    return end, np.concatenate(([end], o[-1:], np.resize(w, N)))


def step(wk, batch, bonus, prefix):
    if stock_path("plookup"):
        return None
    xs, key, live, tree = [], [], 0, wk._tree
    for r in batch.reqs:  # host: request tokens only, alike on all ranks
        s = r.__dict__.setdefault("_echo", [-1, Z, None, -1, 0])  # anchor, cursor, prompt ids, last index seen, cursor serial
        end = len(r.origin_input_ids) + len(r.output_ids) - 1
        if end > s[3]:
            w = s[1]
            s[:2], s[3] = host(r, s, np.asarray(r.output_ids, np.int64), end + 1 - len(r.output_ids), end), end
            s[4] = s[4] if s[1] is w else next(SER) * (s[0] >= 0)
        xs.append(s[1])
        key.append(s[4])
        live += s[0] >= 0
    if not live:
        if tree and CNT[2]:
            tree.on.fill_(True)
        CNT[2] = False
        return None
    if key != CNT[3]:  # a cursor changed: one pinned upload of the batch's rows
        x = torch.from_numpy(np.stack(xs)).pin_memory().to(bonus.device, non_blocking=True)
        CNT[3], CNT[4] = key, (x[:, 0], x[:, 1:])
        if CNT[5] is None or CNT[5].device != x.device:
            CNT[5] = torch.arange(wk.block_size, device=x.device)
    off = prefix - CNT[4][0]
    c = off.clamp(0, N + 1 - wk.block_size)
    rows = CNT[4][1].gather(1, c[:, None] + CNT[5])
    use = (c == off) & (rows[:, 0] == bonus)
    if tree:  # a used row's tree pick keeps the chain
        torch.logical_not(use, out=tree.on[: len(use)])
    CNT[:3] = CNT[0] + 1, CNT[1] + live, bool(tree)
    if CNT[0] % 512 == 0:
        logging.getLogger(__name__).info("DFlash prompt lookup: %d steps, %d cursors", *CNT[:2])
    return use[:, None], rows[:, 1:]
