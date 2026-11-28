import torch
import triton
import triton.language as tl

NODES = 0
ROWS = 64
BUILT = False
_BUFFERS = None


def buffers(device=None):
    global _BUFFERS
    if _BUFFERS is None:
        n = torch.arange(NODES, dtype=torch.int32, device=device)
        chain = torch.stack(((n - 1).clamp(min=0), n, (2 << n) - 1))
        _BUFFERS = (
            torch.zeros((ROWS, NODES), dtype=torch.int64, device=device),
            chain[:, None].repeat(1, ROWS, 1),
            torch.zeros((3, ROWS, NODES), dtype=torch.int64, device=device),
        )
    return _BUFFERS


@triton.jit
def _open_children(scores_ptr, base, taken, log_p, ks, top_k: tl.constexpr):
    x = tl.load(scores_ptr + base * top_k + ks).to(tl.float32)
    peak = tl.max(x, axis=0)
    lp = x - peak - tl.log(tl.sum(tl.exp(x - peak), axis=0)) + log_p
    return tl.where(((taken >> ks) & 1) != 0, -float("inf"), lp)


@triton.jit
def _build_tree_kernel(
    scores_ptr, candidate_ptr, tokens_ptr, meta_ptr, meta_stride,
    slots: tl.constexpr, top_k: tl.constexpr, NODES: tl.constexpr,
):
    row = tl.program_id(0)
    ks = tl.arange(0, top_k)
    ns = tl.arange(0, NODES)
    depth = tl.zeros((NODES,), dtype=tl.int32)
    index = tl.zeros((NODES,), dtype=tl.int32)
    log_p = tl.zeros((NODES,), dtype=tl.float32)
    taken = tl.zeros((NODES,), dtype=tl.int32)
    parent = tl.zeros((NODES,), dtype=tl.int32)
    lp = _open_children(scores_ptr, row * slots * top_k, row * 0, 0.0, ks, top_k)
    first = tl.max(lp, axis=0)
    best = tl.where(ns == 0, first, -float("inf"))
    arg = tl.where(ns == 0, tl.min(tl.where(lp == first, ks, top_k - 1), axis=0), 0)
    for node in tl.static_range(1, NODES):
        value = tl.max(best, axis=0)
        src = tl.minimum(tl.min(tl.where(best == value, ns, NODES), axis=0), node - 1)
        src = tl.where(value > -float("inf"), src, 0)
        at_src = ns == src
        child = tl.sum(tl.where(at_src, arg, 0), axis=0)
        d = tl.sum(tl.where(at_src, depth, 0), axis=0) + 1
        src_index = tl.sum(tl.where(at_src, index, 0), axis=0)
        src_log_p = tl.sum(tl.where(at_src, log_p, 0.0), axis=0)
        src_taken = tl.sum(tl.where(at_src, taken, 0), axis=0) | ((child * 0 + 1) << child)
        lp = _open_children(scores_ptr, (row * slots + d - 1) * top_k + src_index, src_taken, src_log_p, ks, top_k)
        src_best = tl.max(lp, axis=0)
        src_arg = tl.min(tl.where(lp == src_best, ks, top_k - 1), axis=0)
        lp = _open_children(scores_ptr, (row * slots + tl.minimum(d, slots - 1)) * top_k + child, row * 0, value, ks, top_k)
        node_best = tl.where(d < slots, tl.max(lp, axis=0), -float("inf"))
        node_arg = tl.min(tl.where(lp == node_best, ks, top_k - 1), axis=0)
        at_node = ns == node
        best = tl.where(at_src, src_best, tl.where(at_node, node_best, best))
        arg = tl.where(at_src, src_arg, tl.where(at_node, node_arg, arg))
        taken = tl.where(at_src, src_taken, taken)
        depth = tl.where(at_node, d, depth)
        index = tl.where(at_node, child, index)
        log_p = tl.where(at_node, value, log_p)
        parent = tl.where(at_node, src, parent)
    spine = tl.zeros((NODES,), dtype=tl.int32)
    tip = 0
    for d in tl.static_range(1, slots + 1):
        tip = tl.min(tl.where((parent == tip) & (ns > 0), ns, NODES), axis=0)
        spine = tl.where(ns == tip, d, spine)
    off_spine = (ns > 0) & (spine == 0)
    order = tl.where(off_spine, tl.max(spine, axis=0) + tl.cumsum(off_spine.to(tl.int32), axis=0), spine)
    parent = tl.sum(tl.where(parent[:, None] == ns[None, :], order[None, :], 0), axis=1)
    mask = tl.where(ns == 0, 1, 0)
    for node in tl.static_range(1, NODES):
        above = ns == tl.sum(tl.where(order == node, parent, 0), axis=0)
        mask = tl.where(ns == node, tl.sum(tl.where(above, mask, 0), axis=0) | ((ns * 0 + 1) << ns), mask)
    token = tl.load(candidate_ptr + (row * slots + depth - 1) * top_k + index, mask=ns > 0, other=0)
    base = row * NODES
    tl.store(tokens_ptr + base + order, token)
    tl.store(meta_ptr + base + order, parent)
    tl.store(meta_ptr + meta_stride + base + order, depth)
    tl.store(meta_ptr + 2 * meta_stride + base + ns, mask)


def build_tree(candidate_ids, scores):
    batch, slots, top_k = candidate_ids.shape
    tokens, meta, _ = buffers()
    _build_tree_kernel[(min(batch, ROWS),)](
        scores.contiguous(), candidate_ids.contiguous(), tokens, meta, meta.stride(0),
        slots=slots, top_k=top_k, NODES=NODES, num_warps=1,
    )


@triton.jit
def _accept_tree_kernel(
    tokens_ptr, meta_ptr, meta_stride, predict_ptr, prefix_lens_ptr, locs_ptr, accept_lens_ptr,
    commit_lens_ptr, bonus_ptr, out_tokens_ptr, new_seq_lens_ptr, path_ptr, path_stride,
    NODES: tl.constexpr,
):
    row = tl.program_id(0)
    ns = tl.arange(0, NODES)
    base = row * NODES
    token = tl.load(tokens_ptr + base + ns)
    parent = tl.load(meta_ptr + base + ns)
    depth = tl.load(meta_ptr + meta_stride + base + ns)
    mask = tl.load(meta_ptr + 2 * meta_stride + base + ns)
    match = (ns > 0) & (token == tl.load(predict_ptr + base + parent))
    unmatched = ~(tl.sum(tl.where(match, (ns * 0 + 1) << ns, 0), axis=0) | 1)
    accepted = (mask & unmatched) == 0
    key = tl.max(tl.where(accepted, depth * NODES + (NODES - 1 - ns), 0), axis=0)
    accept_len = key // NODES
    last = NODES - 1 - key % NODES
    bonus = tl.load(predict_ptr + base + last)
    on_path = ((tl.sum(tl.where(ns == last, mask, 0), axis=0) >> ns) & 1) != 0
    at_depth = on_path[None, :] & (depth[None, :] == ns[:, None])
    path = tl.where(ns <= accept_len, tl.sum(tl.where(at_depth, ns[None, :], 0), axis=1), ns)
    path_token = tl.load(tokens_ptr + base + path)
    below = tl.sum(tl.where(ns[None, :] == ns[:, None] + 1, path_token[None, :], 0), axis=1)
    out = tl.where(ns < accept_len, below, tl.where(ns == accept_len, bonus, 0))
    tl.store(accept_lens_ptr + row, accept_len)
    tl.store(commit_lens_ptr + row, accept_len + 1)
    tl.store(bonus_ptr + row, bonus)
    tl.store(out_tokens_ptr + base + ns, out)
    tl.store(new_seq_lens_ptr + row, tl.load(prefix_lens_ptr + row) + accept_len + 1)
    tl.store(path_ptr + base + ns, (base + path).to(tl.int64))
    tl.store(path_ptr + path_stride + base + ns, path_token)
    tl.store(path_ptr + 2 * path_stride + base + ns, tl.load(locs_ptr + base + path))


def accept_tree(tokens, predict, prefix_lens, locs, outs):
    _, meta, path = buffers()
    _accept_tree_kernel[(predict.shape[0],)](
        tokens, meta, meta.stride(0), predict, prefix_lens, locs, *outs, path, path.stride(0),
        NODES=NODES, num_warps=1,
    )
    return path[:, : predict.shape[0]]


@triton.jit
def _move_rows_kernel(data_ptrs, strides, tgt_ptr, src_ptr, NODES: tl.constexpr, TILE: tl.constexpr):
    buf = tl.program_id(0)
    row = tl.program_id(1)
    stride = tl.load(strides + buf)
    base = tl.cast(tl.load(data_ptrs + buf), tl.pointer_type(tl.uint8))
    ns = tl.arange(0, NODES)
    src = tl.load(src_ptr + row * NODES + ns)
    tgt = tl.load(tgt_ptr + row * NODES + ns)
    for start in range(0, stride, TILE):
        offs = start + tl.arange(0, TILE)
        mask = (offs < stride)[None, :]
        vals = tl.load(base + src[:, None] * stride + offs[None, :], mask=mask)
        tl.debug_barrier()  # every source row read before any target row of the request is written
        tl.store(base + tgt[:, None] * stride + offs[None, :], vals, mask=mask)


def _move_pools(pool):
    subs = (getattr(pool, "full_kv_pool", None), getattr(pool, "swa_kv_pool", None))
    for sub in subs:
        if sub is None:
            return None
        if not sub.layer_num:
            continue
        if (getattr(sub, "_kv_copy_config", None) is None or getattr(sub, "use_native_move_kv_cache", True)
                or getattr(sub, "use_hnd", True) or getattr(sub, "native_k_scale_buffer", None) is not None):
            return None
    return subs


def move_rows(pool, tgt, src):
    # One request's NODES rows per program: no [256, tile] pointer tensors to spill.
    full, swa = _move_pools(pool)
    t_swa, s_swa = pool.translate_loc_from_full_to_swa(tgt), pool.translate_loc_from_full_to_swa(src)
    for sub, t, s in ((full, tgt, src), (swa, t_swa, s_swa)):
        if sub.layer_num:
            _move_rows_kernel[(sub.data_ptrs.numel(), t.shape[0])](
                sub.data_ptrs, sub.data_strides, t.long(), s.long(), NODES=NODES, TILE=128, num_warps=2,
            )
