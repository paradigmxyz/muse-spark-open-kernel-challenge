"""Plan and verify paths from the released DFlash selector lattice."""

import torch
import triton
import triton.language as tl


@triton.jit
def _propose(
    ids,
    scores,
    anchor,
    tokens,
    parents,
    depths,
    paths,
    S: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
):
    batch = tl.program_id(0)
    cs = tl.arange(0, K)
    lane = tl.arange(0, N * K)
    nodes = tl.arange(0, N)
    node_depth = tl.full((N,), 0, tl.int32)
    node_mask = tl.where(nodes == 0, 1, 0).to(tl.int32)
    frontier = tl.full((N * K,), -float("inf"), tl.float32)
    current_depth = 0
    prev = 0
    reached = 0.0
    tl.store(tokens + batch * N, tl.load(anchor + batch))
    tl.store(parents + batch * N, -1)
    tl.store(depths + batch * N, 0)
    tl.store(paths + batch * N, 1)
    for step in tl.static_range(N - 1):
        slot = tl.minimum(current_depth, S - 1)
        edge = tl.load(scores + ((batch * S + slot) * K + prev) * K + cs).to(tl.float32)
        edge -= tl.max(edge, axis=0)
        lp = edge - tl.log(tl.sum(tl.exp(edge), axis=0)) + reached
        expanded = tl.gather(lp, lane % K, axis=0)
        frontier = tl.where(
            (lane // K == step) & (current_depth < S), expanded, frontier
        )
        chosen = tl.argmax(frontier, axis=0, tie_break_left=True).to(tl.int32)
        reached = tl.max(frontier, axis=0)
        frontier = tl.where(lane == chosen, -float("inf"), frontier)
        parent = chosen // K
        prev = chosen % K
        depth = 1 + tl.sum(tl.where(nodes == parent, node_depth, 0), axis=0)
        token = tl.load(ids + (batch * S + depth - 1) * K + prev)
        mask = tl.sum(tl.where(nodes == parent, node_mask, 0), axis=0) | (
            1 << (step + 1)
        )
        current_depth = depth
        node_depth = tl.where(nodes == step + 1, depth, node_depth)
        node_mask = tl.where(nodes == step + 1, mask, node_mask)
        tl.store(tokens + batch * N + step + 1, token)
        tl.store(parents + batch * N + step + 1, parent)
        tl.store(depths + batch * N + step + 1, depth)
        tl.store(paths + batch * N + step + 1, mask)


@triton.jit
def _follow(tokens, parents, predictions, dst, path, lengths, N: tl.constexpr):
    b = tl.program_id(0)
    i = tl.arange(0, N)
    token = tl.load(tokens + b * N + i)
    parent = tl.load(parents + b * N + i)
    active = tl.full((), True, tl.int1)
    current = 0
    count = 0
    for j in tl.static_range(N):
        bonus = tl.load(predictions + b * N + current)
        tl.store(dst + b * N + j, tl.where(active, bonus, 0))
        tl.store(path + b * N + j, tl.where(active, current, 0))
        count += active.to(tl.int32)
        child = tl.min(tl.where((parent == current) & (token == bonus), i, N), axis=0)
        active = active & (child < N)
        current = tl.minimum(child, N - 1)
    tl.store(lengths + b, count)


@triton.jit
def _finish(
    q,
    k,
    v,
    table,
    base,
    lse,
    prefixes,
    depths,
    paths,
    result,
    N: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    Q: tl.constexpr,
    PG_STRIDE: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    req = row // N
    prefix = tl.load(prefixes + req)
    if prefix < 0:
        d = tl.arange(0, D)
        tl.store(result + (row * H + head) * D + d, tl.full((D,), 0, tl.float32))
        return
    depth = tl.load(depths + row)
    ancestry = tl.load(paths + row)
    common = tl.maximum(0, prefix + N - WINDOW) if WINDOW else 0
    # One vector tile holds the request's own nodes and its at most N-1
    # extra left-edge keys. Only ancestors can supply a speculative key.
    if WINDOW:
        slot = tl.arange(0, 2 * N)
        pos = tl.where(slot < N, prefix + slot, common - 1 - (slot - N))
        valid = tl.where(
            slot < N,
            ((ancestry >> (slot % N)) & 1) != 0,
            (pos >= 0) & (pos >= prefix + depth - WINDOW + 1),
        )
    else:
        slot = tl.arange(0, N)
        pos = prefix + slot
        valid = ((ancestry >> slot) & 1) != 0
    page = tl.load(table + req * PG_STRIDE + pos // P, valid, other=0)
    d = tl.arange(0, D)
    addr = (((page.to(tl.int64) * P + pos % P) * HK + head // (H // HK)) * D)[
        :, None
    ] + d[None, :]
    def_type = tl.pointer_type(tl.uint8)
    keys = (
        tl.load(k.to(def_type) + addr, valid[:, None], other=0)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
    )
    values = (
        tl.load(v.to(def_type) + addr, valid[:, None], other=0)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
    )
    off = (row * H + head) * D + d
    query = tl.load(q + off).to(tl.float32)
    s = tl.where(valid, tl.sum(keys * query[None, :], 1) * SCALE, -float("inf"))
    ll = tl.load(lse + head * Q + row)
    ll = tl.where(prefix > common, ll, -float("inf"))
    prev = tl.load(base + off).to(tl.float32)
    prev = tl.where(prefix > common, prev, 0.0)
    m = tl.maximum(ll, tl.max(s, 0))
    a = tl.exp(ll - m)
    w = tl.exp(s - m)
    y = (a * prev + tl.sum(w[:, None] * values, 0)) / (a + tl.sum(w, 0))
    tl.store(result + off, y)


@triton.jit
def _compact(ptrs, strides, slots, path, lengths, W: tl.constexpr, TILE: tl.constexpr):
    req = tl.program_id(0)
    layer = tl.program_id(1)
    row = tl.arange(0, W)
    chosen = tl.load(path + req * W + row)
    live = (row < tl.load(lengths + req)) & (chosen != row)
    if tl.sum(live.to(tl.int32), 0) != 0:
        source = tl.load(slots + req * W + chosen, live, 0).to(tl.int64)
        target = tl.load(slots + req * W + row, live, 0).to(tl.int64)
        offset = tl.program_id(2) * TILE + tl.arange(0, TILE)
        stride = tl.load(strides + layer)
        mask = live[:, None] & (offset[None, :] < stride)
        base = tl.load(ptrs + layer).to(tl.pointer_type(tl.uint8))
        saved = tl.load(base + source[:, None] * stride + offset[None, :], mask, 0)
        # All slots for this request and byte tile belong to one CTA. A later
        # source can also be an earlier destination, so finish every load first.
        tl.debug_barrier()
        tl.store(base + target[:, None] * stride + offset[None, :], saved, mask)


def compact_rows(ptrs, strides, max_row_bytes, slots, path, lengths):
    batch, width = slots.shape
    tile = 128
    _compact[(batch, ptrs.numel(), triton.cdiv(max_row_bytes, tile))](
        ptrs, strides, slots, path, lengths, width, tile, num_warps=4
    )


@triton.jit
def _stage(
    lens,
    proposed_depths,
    proposed_paths,
    depths,
    paths,
    positions,
    prefix,
    common,
    left,
    batch,
    WINDOW: tl.constexpr,
    WIDTH: tl.constexpr,
    TREE: tl.constexpr,
):
    req = tl.program_id(0)
    node = tl.arange(0, WIDTH)
    length = tl.load(lens + req, req < batch, -1).to(tl.int32)
    ix = req * WIDTH + node
    if TREE:
        depth = tl.load(proposed_depths + ix, req < batch, 0)
        mask = tl.load(proposed_paths + ix, req < batch, 1)
    else:
        depth = node
        mask = (2 << node) - 1
    tl.store(depths + ix, depth)
    tl.store(paths + ix, mask)
    tl.store(positions + ix, length + depth)
    tl.store(prefix + req, length)
    tl.store(common + req, tl.maximum(length, 0))
    tl.store(left + req, tl.maximum(length + WIDTH - WINDOW, 0))


class VerifyTree:
    """Fixed graph inputs for greedy target verification on a paged Muse model."""

    @classmethod
    def for_runner(cls, runner, args, width):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )
        from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.models.muse_spark import MuseSparkTextForCausalLM
        from sglang.srt.runtime_context import get_exec, get_parallel
        from sglang.srt.speculative.ragged_verify import (
            RaggedVerifyMode,
            read_ragged_verify_mode,
        )

        backend = runner.attn_backend
        if isinstance(backend, HybridAttnBackend):
            backend = backend._select_backend(ForwardMode.TARGET_VERIFY)
        if not (
            isinstance(runner.model, MuseSparkTextForCausalLM)
            and type(backend) is FlashAttentionBackend
            and backend.fa_impl_ver == 3
            and width in (8, 16)
            and backend.speculative_num_draft_tokens == width
            and backend.topk <= 1
            and not backend.use_mla
            and not backend.fa_skip_kv_cache
            and backend.local_attn_builder is None
            and backend.kv_cache_dtype == torch.float8_e4m3fn
            and not backend.kv_cache_is_mxfp8
            and backend._kv_shard_pool is None
            and not backend.kv_index_translator.is_translating
            and backend.page_size == 128
            and isinstance(backend.token_to_kv_pool, SWAKVPool)
            and torch.cuda.get_device_capability(runner.device)[0] == 9
            and read_ragged_verify_mode() is RaggedVerifyMode.STATIC
            and get_parallel().attn_dcp_size == 1
            and get_parallel().pp_size == 1
            and not getattr(args, "enable_lora", False)
            and not getattr(args, "enable_two_batch_overlap", False)
        ):
            return None
        pool = backend.token_to_kv_pool
        for bank in (pool.full_kv_pool, pool.swa_kv_pool):
            if type(bank) is not MHATokenToKVPool or bank.use_hnd or not bank.layer_num:
                return None
        windows = set()
        for model_layer in runner.model.model.language_model.layers:
            attn = model_layer.self_attn.attn
            if attn.sliding_window_size is not None and attn.sliding_window_size >= 0:
                windows.add(attn.sliding_window_size + 1)
            if (
                attn.is_cross_attention
                or attn.logit_cap
                or attn.k_scale is not None
                or attn.v_scale is not None
                or attn.head_dim != 64
                or attn.v_head_dim != 64
            ):
                return None
        if len(windows) != 1 or min(windows) < width:
            return None
        buckets = get_exec().graph.cuda_graph_config.decode.bs or []
        if not buckets:
            return None
        tree = cls(pool, max(buckets), runner.device, windows.pop(), width)
        backend.dflash_verify_tree = tree
        return tree

    def __init__(self, pool, max_bs, device, window, width):
        self.width = width
        self.window = window
        self.pool = pool
        self.max_bs = max_bs
        shape = (max_bs, self.width)
        # One broadcast synchronizes both the proposal and its topology when
        # the target group requests selector synchronization.
        self.plan = torch.zeros((4, *shape), dtype=torch.int32, device=device)
        self.proposals, self.parents, self.draft_depths, self.draft_paths = (
            self.plan.unbind(0)
        )
        self.accepted_path = torch.empty_like(self.parents)
        chain = torch.arange(self.width, device=device, dtype=torch.int32).expand(shape)
        self.depths = chain.clone()
        self.paths = (2 << chain) - 1
        self.positions = torch.zeros(shape, device=device, dtype=torch.int64)
        self.prefix = torch.full((max_bs,), -1, dtype=torch.int32, device=device)
        self.common = torch.zeros_like(self.prefix)
        self.left = torch.zeros_like(self.prefix)

    def propose(self, candidate_ids, scores, anchor):
        bs, steps, topk = candidate_ids.shape
        if bs <= self.max_bs:
            _propose[(bs,)](
                candidate_ids.contiguous(),
                scores.contiguous(),
                anchor.contiguous(),
                self.proposals,
                self.parents,
                self.draft_depths,
                self.draft_paths,
                steps,
                topk,
                self.width,
                num_warps=1,
            )

    def stage(self, prefix_lens, branch):
        bs = prefix_lens.numel()
        _stage[(self.max_bs,)](
            prefix_lens,
            self.draft_depths,
            self.draft_paths,
            self.depths,
            self.paths,
            self.positions,
            self.prefix,
            self.common,
            self.left,
            bs,
            self.window,
            self.width,
            branch,
            num_warps=1,
        )
        return self.positions[:bs].reshape(-1)

    def attend(self, q, keys, values, table, cuq, left_window, scale):
        from sgl_kernel.flash_attn import flash_attn_with_kvcache

        bs = q.shape[0] // self.width
        prefix = self.prefix[:bs]
        window = left_window + 1 if left_window is not None and left_window >= 0 else 0
        left = self.left[:bs] if window else None
        common, lse, *_ = flash_attn_with_kvcache(
            q,
            keys,
            values,
            page_table=table,
            cache_seqlens=self.common[:bs],
            cache_leftpad=left,
            cu_seqlens_q=cuq,
            max_seqlen_q=self.width,
            causal=False,
            softmax_scale=scale,
            return_softmax_lse=True,
        )
        result = torch.empty_like(common)
        _finish[(q.shape[0], q.shape[1])](
            q,
            keys,
            values,
            table,
            common,
            lse,
            prefix,
            self.depths,
            self.paths,
            result,
            self.width,
            q.shape[1],
            keys.shape[2],
            keys.shape[3],
            keys.shape[1],
            q.shape[0],
            table.stride(0),
            window,
            scale,
            num_warps=4,
        )
        return result

    def follow(self, candidates, target, out_tokens, commit_lens):
        bs = candidates.shape[0]
        _follow[(bs,)](
            candidates,
            self.parents,
            target.contiguous(),
            out_tokens,
            self.accepted_path,
            commit_lens,
            self.width,
            num_warps=1,
        )
        return self.accepted_path[:bs]

    def commit(self, slots, path, lengths):
        for bank, locations in (
            (self.pool.full_kv_pool, slots),
            (self.pool.swa_kv_pool, self.pool.translate_loc_from_full_to_swa(slots)),
        ):
            row_bytes = max(bank.row_dim, bank.v_row_dim) * bank.store_dtype.itemsize
            compact_rows(
                bank.data_ptrs, bank.data_strides, row_bytes, locations, path, lengths
            )
