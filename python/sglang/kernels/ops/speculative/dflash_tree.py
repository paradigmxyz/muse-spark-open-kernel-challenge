"""DFlash tree verify: build a best-first draft tree from the selector lattice, accept along it, and move the
accepted branch's K/V to sequential slots. All launches are graph-capturable and read nothing back to the host.

A node is a candidate at slot depth - 1 under its parent; node 0 is the verified anchor. Parents precede their
children and siblings carry distinct tokens. A tree of at most 16 nodes is one int64 per node, the payload ranks
take from rank 0: token | parent << 32 | depth << 36 | ancestor bits << 40 (bit m = node m, self included).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _log_softmax(row):
    peak = tl.max(row, 0)
    return row - peak - tl.log(tl.sum(tl.exp(row - peak), 0))


@triton.jit
def _tree_build_kernel(cand_ptr, score_ptr, anchor_ptr, packed_ptr, G: tl.constexpr, K: tl.constexpr,
                       N: tl.constexpr):
    b = tl.program_id(0)
    node = tl.arange(0, N)
    kid = tl.arange(0, K)
    scores = score_ptr + b * G * K * K
    # frontier[n, c]: path log-probability of child c of admitted node n; -inf once taken.
    root = _log_softmax(tl.load(scores + kid))
    frontier = tl.where(node[:, None] == 0, root[None, :], float("-inf"))
    depth = tl.zeros([N], tl.int32)
    anc = tl.where(node == 0, 1, 0)
    packed = tl.zeros([N], tl.int64) + tl.load(anchor_ptr + b)
    for i in tl.static_range(1, N):
        flat = tl.reshape(frontier, [N * K])
        best = tl.max(flat, 0)
        # Ties take the lowest (node, candidate) index, so the tree is a pure function of the lattice.
        pick = tl.argmax(flat, 0).to(tl.int32)
        parent = pick // K
        cand = pick % K
        d = tl.sum(tl.where(node == parent, depth, 0), 0) + 1
        frontier = tl.where((node[:, None] == parent) & (kid[None, :] == cand), float("-inf"), frontier)
        token = tl.load(cand_ptr + (b * G + d - 1) * K + cand)
        # A node at depth d sits in slot d - 1; its children come from slot d, if there is one.
        row = tl.load(scores + d * K * K + cand * K + kid, mask=(kid < K) & (d < G), other=0.0)
        child = tl.where(d < G, best + _log_softmax(row), float("-inf"))
        frontier = tl.where(node[:, None] == i, child[None, :], frontier)
        depth = tl.where(node == i, d, depth)
        anc = tl.where(node == i, tl.sum(tl.where(node == parent, anc, 0), 0) | (1 << i), anc)
        packed = tl.where(node == i, (parent.to(tl.int64) << 32) | token, packed)
    packed = packed | (depth.to(tl.int64) << 36) | (anc.to(tl.int64) << 40)
    tl.store(packed_ptr + b * N + node, packed)


@triton.jit
def _tree_unpack_kernel(packed_ptr, prefix_ptr, ids_ptr, pos_ptr, depth_ptr, anc_ptr, N: tl.constexpr):
    b = tl.program_id(0)
    node = tl.arange(0, N)
    packed = tl.load(packed_ptr + b * N + node)
    depth = ((packed >> 36) & 0xF).to(tl.int32)
    tl.store(ids_ptr + b * N + node, packed & 0xFFFFFFFF)
    tl.store(pos_ptr + b * N + node, tl.load(prefix_ptr + b) + depth)
    tl.store(depth_ptr + b * N + node, depth)
    tl.store(anc_ptr + b * N + node, ((packed >> 40) & 0xFFFF).to(tl.int32))


@triton.jit
def _tree_accept_kernel(packed_ptr, target_ptr, prefix_ptr, accept_ptr, commit_ptr, bonus_ptr, out_tokens_ptr,
                        new_seq_ptr, path_ptr, N: tl.constexpr):
    b = tl.program_id(0)
    node = tl.arange(0, N)
    packed = tl.load(packed_ptr + b * N + node)
    token = packed & 0xFFFFFFFF
    parent = ((packed >> 32) & 0xF).to(tl.int32)
    depth = ((packed >> 36) & 0xF).to(tl.int32)
    anc = ((packed >> 40) & 0xFFFF).to(tl.int32)
    # Row n's target argmax is the token after node n; a node matches if its token is its parent's.
    match = (token == tl.load(target_ptr + b * N + parent)) | (node == 0)
    accepted = (anc & ~tl.sum(tl.where(match, 1 << node, 0), 0)) == 0
    # Sibling tokens are distinct, so the accepted nodes form one root path.
    n_acc = tl.max(tl.where(accepted, depth, -1), 0)
    deepest = tl.sum(tl.where(accepted & (depth == n_acc), node, 0), 0)
    bonus = tl.load(target_ptr + b * N + deepest)
    tl.store(out_tokens_ptr + b * N + node, tl.zeros([N], tl.int64))
    tl.store(path_ptr + b * N + node, b * N + node)
    tl.debug_barrier()
    tl.store(out_tokens_ptr + b * N + depth - 1, token, mask=accepted & (node > 0))
    tl.store(out_tokens_ptr + b * N + n_acc, bonus)
    # path[b * N + d] = flat verify row of accepted depth d; rows past the accept length map to themselves.
    tl.store(path_ptr + b * N + depth, b * N + node, mask=accepted)
    tl.store(accept_ptr + b, n_acc)
    tl.store(commit_ptr + b, n_acc + 1)
    tl.store(bonus_ptr + b, bonus)
    tl.store(new_seq_ptr + b, tl.load(prefix_ptr + b) + n_acc + 1)


# Fixed row block: a multiple of every tree width (<= 16), so each request's rows stay in one program (in-place
# safe), and nothing compiled depends on the batch. Runtime arguments are not specialized for the same reason.
_MOVE_ROWS = 256


@triton.jit(do_not_specialize=["n_full", "full_window_ptr", "swa_window_ptr", "path_ptr", "num_rows", "stride"])
def _tree_move_kv_kernel(buf_ptrs, n_full, full_window_ptr, swa_window_ptr, path_ptr, num_rows, stride,
                         ROWS: tl.constexpr, WORDS: tl.constexpr):
    # Program (buffer, row block); buffers below n_full are full-attention layers, the rest sliding.
    base = tl.load(buf_ptrs + tl.program_id(0)).to(tl.pointer_type(tl.int64))
    row = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    word = tl.arange(0, WORDS)
    src_row = tl.load(path_ptr + row, mask=row < num_rows, other=0)
    move = (row < num_rows) & (src_row != row)
    window = tl.where(tl.program_id(0) < n_full, full_window_ptr, swa_window_ptr)
    src = tl.load(window + src_row, mask=move, other=0)
    tgt = tl.load(window + row, mask=move, other=0)
    vals = tl.load(base + src[:, None] * stride + word[None, :], mask=move[:, None])
    tl.debug_barrier()  # one row's target can be another's source: all warps load before any stores
    tl.store(base + tgt[:, None] * stride + word[None, :], vals, mask=move[:, None])


def tree_build(candidate_ids, scores, anchor_ids, packed_out):
    """[bs, G, K] ids and [bs, G, K, K] scores -> the packed best-first tree [bs, N], N <= 16."""
    bs, gamma, top_k = candidate_ids.shape
    assert packed_out.shape[1] <= 16, "the packed node keeps parent and depth in 4 bits"
    _tree_build_kernel[(bs,)](candidate_ids, scores, anchor_ids, packed_out, G=gamma, K=top_k,
                              N=packed_out.shape[1], num_warps=4)


def tree_unpack(packed, prefix_lens, ids_out, positions_out, depth_out, anc_out):
    """Verify ids, positions (prefix + depth), depth and ancestor bits of a packed tree."""
    _tree_unpack_kernel[(packed.shape[0],)](packed, prefix_lens, ids_out, positions_out, depth_out, anc_out,
                                            N=packed.shape[1], num_warps=1)


def tree_accept(packed, target_predict, prefix_lens, accept_len, commit_lens, bonus, out_tokens, new_seq_lens,
                path_rows):
    """The chain accept outputs, plus path_rows [bs * N]: the flat verify row committed at each depth."""
    _tree_accept_kernel[(packed.shape[0],)](packed, target_predict, prefix_lens, accept_len, commit_lens, bonus,
                                            out_tokens, new_seq_lens, path_rows, N=packed.shape[1], num_warps=1)


def tree_move_kv(buf_ptrs, n_full, full_window, swa_window, path_rows, row_bytes, stride_bytes):
    """Copy each committed row's K/V from its node's window slot to its depth's, in every layer, in one launch.
    The windows are the verify window's physical write ids in each sub-pool; rows are stride_bytes apart."""
    num_rows = full_window.numel()
    grid = (buf_ptrs.numel(), triton.cdiv(num_rows, _MOVE_ROWS))
    _tree_move_kv_kernel[grid](buf_ptrs, n_full, full_window, swa_window, path_rows, num_rows, stride_bytes // 8,
                               ROWS=_MOVE_ROWS, WORDS=row_bytes // 8, num_warps=4)


def tree_warm_up(*, width, gamma, top_k, row_bytes, device):
    """Compile every tree kernel for one width before serving; their compiled variants depend only on the width,
    the lattice shape and the K/V row size, never on the batch."""
    packed = torch.zeros((1, width), dtype=torch.int64, device=device)
    cand = torch.zeros((1, gamma, top_k), dtype=torch.int64, device=device)
    scores = torch.zeros((1, gamma, top_k, top_k), dtype=torch.float32, device=device)
    i32 = torch.zeros((1, width), dtype=torch.int32, device=device)
    i64 = torch.zeros((1, width), dtype=torch.int64, device=device)
    one32, one64 = torch.zeros(1, dtype=torch.int32, device=device), torch.zeros(1, dtype=torch.int64, device=device)
    tree_build(cand, scores, one64, packed)
    tree_unpack(packed, one64, i64, i64.clone(), i32, i32.clone())
    path = torch.arange(width, dtype=torch.int64, device=device).view(1, width)
    tree_accept(packed, i64, one64, one32, one32.clone(), one64.clone(), i64.clone(), one64.clone(), path)
    row = torch.zeros((width, row_bytes), dtype=torch.uint8, device=device)
    ptrs = torch.tensor([row.data_ptr()], dtype=torch.int64, device=device).view(torch.uint64)
    window = torch.arange(width, dtype=torch.int64, device=device)
    tree_move_kv(ptrs, 1, window, window, path, row_bytes, row_bytes)
