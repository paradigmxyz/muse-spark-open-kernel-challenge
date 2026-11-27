"""Hopper FP8 target verify: sliding _attend or full vfa7, then norm/gate.

SGLANG_ENABLE_DFLASH_TOKEN_TREE defaults on; off uses causal chains without tree
buffers. DFlash's network, weights and candidate selector are unchanged. The
selector supplies 16x16 lattice scores for each of seven draft positions.
build_tree spends the eight verify rows (--speculative-num-draft-tokens) on
the root plus seven best-first nodes by summed log-probability. Target rows use
unchanged kernels/numerics and attend to their prefix and ancestors; Tree.words
encodes ancestor bits and depth. walk retains the longest path matching every
target greedy prediction, then packs it into rows 0.. for normal acceptance,
KV and draft-cache handling. Prompt-lookup rows remain chains. If any layer
falls back to FA3's causal mask, disable trees for the worker and commit only
that step's root prediction.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark.hopper import prefill_fmha
from sglang.srt.speculative.dflash_prompt_lookup import gram_bit

logger = logging.getLogger(__name__)
LOG2E = 1.4426950408889634
HQ, HKV, D, TOKENS = 16, 2, 64, 8
TREE_ON = envs.SGLANG_ENABLE_DFLASH_TOKEN_TREE.get()
# Speed only: these pick the proposed tokens; verify stays exact greedy. Set from served reads.
RANK_COST, GRAM_WEIGHT, SURE, UNSURE = 0.2, 1.5, float("inf"), -2.5  # see build_tree


def fall_back(backend, fb=None):
    """A target verify ran FA3's causal mask: token trees stay off (that step's walk commits the root only)."""
    t = getattr(backend, "tree", None)
    if TREE_ON and t and (fb is None or fb.forward_mode.is_target_verify()):
        if not t.fallback:
            logger.warning(
                "A target verify ran FA3's causal mask: DFLASH token trees are off"
            )
        t.fallback = True


@triton.jit
def _ex2(x):
    return tl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _attend(
    Q,
    KC,
    VC,
    PT,
    LENS,
    TREE,
    PO,
    PM,
    pt_stride,
    scale,
    wl,
    num_rows,
    S: tl.constexpr,
    KB: tl.constexpr,
    IS_TREE: tl.constexpr,
):
    tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    blk, h, b = pid % S, (pid // S) % 2, pid // (2 * S)
    c = tl.arange(0, 64)
    tok = c // 8
    row = (b * 8 + tok) * 16 + h * 8 + c % 8
    seq_len = tl.load(LENS + b)
    if IS_TREE:  # a row sits at its depth
        word = tl.load(TREE + b * 8 + tok)
        pos = seq_len - 8 + ((word >> 8) & 7)
    else:
        pos = seq_len - 8 + tok
    key = tl.maximum(seq_len - 8 - wl, 0) + blk * KB + tl.arange(0, KB)
    live = key < seq_len
    slot = tl.load(PT + b * pt_stride + key, mask=live, other=0).to(tl.int64)
    tl.extra.cuda.gdc_wait()
    q = tl.load(Q + row[:, None] * 64 + c[None, :])
    off = slot[:, None] * 128 + h * 64 + c[None, :]
    k = tl.load(KC + off, mask=live[:, None], other=0.0)
    v = tl.load(VC + off, mask=live[:, None], other=0.0)
    x = tl.dot(q, tl.trans(k)) * scale
    if IS_TREE:  # and sees its ancestors' draft keys
        seen = key[None, :] >= pos[:, None] - wl
        if tl.max(key, 0) >= seq_len - 8:
            rel = tl.minimum(tl.maximum(key[None, :] - seq_len + 8, 0), 15)
            seen &= (((word[:, None] & 255) >> rel) & 1) != 0
    else:
        seen = (key[None, :] <= pos[:, None]) & (key[None, :] >= pos[:, None] - wl)
    x = tl.where(seen, x, -float("inf"))
    m = tl.maximum(tl.max(x, 1), -1e30)
    p = _ex2(x - m[:, None])
    l = tl.sum(p, 1)
    # FP16 P has seven more fraction bits than FA3's E4M3. E4M3 V widens exactly.
    # QK, PV and the pre-cast row sum accumulate in FP32.
    o = tl.dot(p.to(tl.float16), v.to(tl.float16))
    o = o / tl.maximum(l, 1e-30)[:, None]
    out = blk * num_rows + row
    tl.store(PO + out[:, None] * 64 + c[None, :], o)
    tl.store(PM + out * 2, m)
    tl.store(PM + out * 2 + 1, l)


@triton.jit
def _merge(PO, PM, G, OUT, g_stride, eps, num_rows, s, S_POT: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0)
    blk, cols = tl.arange(0, S_POT), tl.arange(0, 64)
    g = tl.load(G + (row // 16) * g_stride + (row % 16) * 64 + cols).to(tl.float32)
    tl.extra.cuda.gdc_wait()
    live, idx = blk < s, blk * num_rows + row
    m = tl.load(PM + idx * 2, mask=live, other=-1e30)
    l = tl.load(PM + idx * 2 + 1, mask=live, other=0.0)
    w = l * _ex2(m - tl.max(m, 0))
    o = tl.load(PO + idx[:, None] * 64 + cols[None, :], mask=live[:, None], other=0.0)
    x = tl.sum(o.to(tl.float32) * w[:, None], 0) / tl.maximum(tl.sum(w, 0), 1e-37)
    x = x.to(tl.bfloat16).to(tl.float32)
    y = x / (tl.sqrt(tl.sum(x * x, 0) / 64 + eps) * (1.0 + tl.exp(-g)))
    tl.store(OUT + row * 64 + cols, y.to(tl.bfloat16))


def _operands(q, layer, backend, fb):
    """The operands of a verify step this module covers (ext: full layers only), or None (FA3)."""
    t = getattr(backend, "tree", None)
    if not (t and fb.forward_mode.is_target_verify()):
        return None
    md, lb = backend.forward_metadata, backend.local_attn_builder
    if (
        layer.logit_cap
        or (layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim, layer.v_head_dim)
        != (HQ, HKV, D, D)
        or backend.num_splits != 0
        or backend.topk > 1
        or getattr(layer, "k_scale", None) is not None
        or getattr(layer, "v_scale", None) is not None
        or md.swa_spec_metadata is not None
        or getattr(fb.spec_info, "ragged_verify_layout", None) is not None
        or (lb and lb.applies(layer, md))
    ):
        return None
    sliding = layer.sliding_window_size > -1
    page_table, k_cache, v_cache = prefill_fmha.paged(backend, layer)
    seq_lens = md.cache_seqlens_int32
    bs = seq_lens.numel()
    ext = None if sliding else prefill_fmha._ext()
    if (
        q.dtype is not torch.float8_e4m3fn
        or q.numel() != bs * TOKENS * HQ * D
        or not (
            q.is_contiguous() and k_cache.is_contiguous() and v_cache.is_contiguous()
        )
        or k_cache.shape[1:] != (1, HKV, D)
        or page_table.dtype is not torch.int32
        or page_table.stride(1) != 1
        or not (sliding or (ext is not None and page_table.shape[0] == bs))
    ):
        return None
    if TREE_ON and t.words is None:
        i = torch.arange(TOKENS, dtype=torch.int32, device=q.device)
        t.words = (((2 << i) - 1) | (i << 8)).repeat(backend.req_to_token.shape[0])
        t.path = torch.empty_like(t.words, dtype=torch.long)
        logger.info(
            "Muse verify attention reads tree words: DFLASH may verify token trees"
        )
    return sliding, page_table, k_cache, v_cache, seq_lens, ext, t.words


def _partials(q, layer, ops):
    sliding, page_table, k_cache, v_cache, seq_lens, ext, words = ops
    wl, dev, bs = layer.sliding_window_size, q.device, seq_lens.numel()
    rows, scale = bs * TOKENS * HQ, float(layer.scaling) * LOG2E
    kb = 64 if bs <= 12 else 128  # H200 tile crossover: 64 <= bs 12, 128 >= bs 14
    s = (
        (wl + TOKENS + kb - 1) // kb
        if sliding
        else max(2, prefill_fmha.sm_count(dev) // bs)
    )
    po = torch.empty(s, rows, D, dtype=torch.float32, device=dev)
    pm = torch.empty(s, rows, 2, dtype=torch.float32, device=dev)
    if sliding:
        _attend[(s * HKV * bs,)](
            q.view(-1),
            k_cache.view(-1),
            v_cache.view(-1),
            page_table,
            seq_lens,
            words,
            po,
            pm,
            page_table.stride(0),
            scale,
            wl,
            rows,
            S=s,
            KB=kb,
            IS_TREE=words is not None,
            num_warps=4,
            num_stages=1,
            launch_pdl=True,
        )
    else:
        one, u8 = prefill_fmha.scale_tensor(1.0, dev), torch.uint8
        args = (page_table, seq_lens, po, pm, one, one, scale, s, words)
        ext.vfa(q.view(u8), k_cache.view(u8), v_cache.view(u8), *args)
    return po, pm, s


def try_attend(q, layer, backend, fb) -> Optional[torch.Tensor]:
    """Verify attention partials + combine for a riding verify step, or None (FA3)."""
    ops = _operands(q, layer, backend, fb)
    if not (ops and (ext := prefill_fmha._ext())):
        return fall_back(backend, fb)
    po, pm, s = _partials(q, layer, ops)
    out = _attn_out(fb, pm.shape[1], q.device)
    ext.combine(po, pm, out, pm.shape[1], s)
    return out


def try_verify(q, gate, layer, norm_gate, backend, fb) -> Optional[torch.Tensor]:
    """rmsnorm(attention) * sigmoid(gate) of a verify step, or None (FA3 + norm-gate)."""
    if not (
        norm_gate._use_o_norm
        and norm_gate._use_o_gate
        and not norm_gate._o_norm.has_weight
        and gate.stride(1) == 1
        and (ops := _operands(q, layer, backend, fb))
    ):
        return fall_back(backend, fb)
    po, pm, s = _partials(q, layer, ops)
    rows, s_pot = pm.shape[1], max(32, triton.next_power_of_2(s))
    out = torch.empty(rows // HQ, HQ * D, dtype=torch.bfloat16, device=q.device)
    _merge[(rows,)](
        po,
        pm,
        gate,
        out,
        gate.stride(0),
        norm_gate._eps,
        rows,
        s,
        S_POT=s_pot,
        num_warps=max(1, s_pot // 64),
        num_stages=1,
        launch_pdl=True,
    )
    return out


@triton.jit
def _build(
    CAND,
    SC,
    ST,
    ALT,
    HIST,
    SEEN,
    ROWS,
    TOK,
    W,
    POS,
    PREFIX,
    K: tl.constexpr,
    NS: tl.constexpr,
    FC: tl.constexpr,
    FB: tl.constexpr,
    RC: tl.constexpr,
    SURE: tl.constexpr,
    UNSURE: tl.constexpr,
    HW: tl.constexpr,
    BITS: tl.constexpr,
    GW: tl.constexpr,
):
    """Expand the highest-scoring frontier node into each free verify row.
    Store its ancestor mask and depth, or a linear chain when lookup wins."""
    batch = tl.program_id(0)
    node, i = tl.arange(0, 8), tl.arange(0, 8 * K)
    scores = SC + batch * 7 * K * K
    row, prefix = (
        tl.load(ROWS + batch).to(tl.int64),
        tl.load(PREFIX + batch).to(tl.int64),
    )
    hist, bits = HIST + row * HW + tl.maximum(prefix, 2), SEEN + row * (BITS // 32)
    cost = RC * (i % K).to(tl.float32)
    words = tl.where(node == 0, 1, 0)
    chain_tokens = tl.load(TOK + batch * 8 + node)
    tree_tokens = chain_tokens
    x3 = chain_tokens
    x2 = tl.load(hist - 1 + 0 * node).to(chain_tokens.dtype)
    g = gram_bit(
        tl.load(hist - 2),
        tl.load(hist - 1),
        tl.load(hist),
        tl.load(CAND + batch * 7 * K + i, mask=i < K, other=0),
        BITS,
    )
    hit = (
        (tl.load(bits + (g >> 5), mask=i < K, other=0) >> (g & 31).to(tl.int32)) & 1
    ).to(tl.float32)
    x = tl.load(scores + i, mask=i < K, other=0.0) - cost
    frontier = tl.where(i < K, x + GW * hit * (1.0 - tl.exp(x)), -float("inf"))
    path_score = tl.max(frontier, 0)
    for t in tl.static_range(1, 8):
        best = tl.argmax(frontier, 0)
        path_score = tl.max(frontier, 0)
        frontier = tl.where(i == best, -float("inf"), frontier)
        parent_word = tl.sum(tl.where(node == best // K, words, 0), 0)
        parent_depth, rank = parent_word >> 8, best % K
        words = tl.where(
            node == t, (parent_word & 255) | (1 << t) | ((parent_depth + 1) << 8), words
        )
        token = tl.load(CAND + (batch * 7 + parent_depth) * K + rank)
        tree_tokens = tl.where(node == t, token, tree_tokens)
        if t < 7:
            p2 = tl.sum(tl.where(node == best // K, x2, 0), 0)
            p3 = tl.sum(tl.where(node == best // K, x3, 0), 0)
            x2, x3 = tl.where(node == t, p3, x2), tl.where(node == t, token, x3)
            child_mask = (i >= K * t) & (i < K * t + K)
            child_token = tl.load(
                CAND + (batch * 7 + parent_depth + 1) * K + i - K * t,
                mask=child_mask,
                other=0,
            )
            g = gram_bit(p2, p3, token, child_token, BITS)
            hit = (
                (
                    tl.load(bits + (g >> 5), mask=child_mask, other=0)
                    >> (g & 31).to(tl.int32)
                )
                & 1
            ).to(tl.float32)
            x = (
                tl.load(
                    scores + ((parent_depth + 1) * K + rank) * K + i - K * t,
                    mask=child_mask,
                    other=0.0,
                )
                - cost
            )
            frontier = tl.where(
                child_mask, path_score + x + GW * hit * (1.0 - tl.exp(x)), frontier
            )
    st = ST + row * NS + FC
    arow = ALT + row * 7 + node - 1
    flag = tl.load(st)
    used = (flag & FB) != 0
    chain = ((flag & 1) != 0) & (
        (used & (path_score < SURE)) | (~used & (path_score < UNSURE))
    )
    if chain != used:  # swap the sources, as fill_block leaves them for its counters
        alt = tl.load(arow, mask=node > 0, other=0).to(chain_tokens.dtype)
        tl.store(arow, chain_tokens.to(tl.int32), mask=node > 0)
        tl.store(st, flag ^ FB)
        chain_tokens = tl.where(node > 0, alt, chain_tokens)
    words = tl.where(chain, ((2 << node) - 1) | (node << 8), words)
    tl.store(
        TOK + batch * 8 + node,
        tl.where(chain, chain_tokens, tree_tokens),
        mask=node > 0,
    )
    tl.store(W + batch * 8 + node, words)
    tl.store(POS + batch * 8 + node, prefix + (words >> 8))


def build_tree(tree, candidates, scores, lookup, rows, tokens, positions, prefix, bs):
    """Build the verify tree using scores summed along each path.
    For rank-adjusted logp x, a seen four-gram adds GRAM_WEIGHT * (1 - exp(x)).
    SURE preserves a lookup chain and UNSURE switches to one for a weak seventh node."""
    if tree.words is None or tree.fallback or scores.shape[1:] != (7, 16, 16):
        return False
    lookup_state = lookup.state
    _build[(bs,)](
        candidates,
        scores,
        lookup_state,
        lookup._alt,
        lookup.hist,
        lookup.seen,
        rows,
        tokens,
        tree.words,
        positions,
        prefix,
        K=16,
        NS=lookup_state.stride(0),
        FC=lookup.FLAGS,
        FB=lookup.FROM_LOOKUP,
        RC=RANK_COST,
        SURE=SURE,
        UNSURE=UNSURE,
        HW=lookup.hist.stride(0),
        BITS=lookup.bits,
        GW=GRAM_WEIGHT,
    )
    return True


@triton.jit
def _walk(TOK, W, PRED, POS, PREFIX, POOL, R2T, r2t_w, HIST, hist_w, IDX):
    """Move the deepest greedy-matching path to the front for token and KV commit."""
    b = tl.program_id(0)
    node = tl.arange(0, 8)
    tok = tl.load(TOK + b * 8 + node)
    words = tl.load(W + b * 8 + node)
    pred = tl.load(PRED + b * 8 + node)
    ances = ((words[:, None] >> node[None, :]) & 1) != 0
    parent = tl.max(
        tl.where(ances & (node[None, :] < node[:, None]), node[None, :], 0), 1
    )
    bad = tl.sum(
        tl.where((tok == tl.gather(pred, parent, 0)) | (node == 0), 0, 1 << node), 0
    )
    depth = tl.where((words & bad) == 0, words >> 8, -1)
    accepted, end = tl.max(depth, 0), tl.argmax(depth, 0)
    on_path = ((tl.gather(words, end[None], 0) >> node) & 1) != 0
    order = tl.sort(tl.where(on_path, words >> 8, 8 + node) * 8 + node, 0) % 8
    sorted_tok, sorted_pred = tl.gather(tok, order, 0), tl.gather(pred, order, 0)
    fill = (tl.gather(sorted_pred, accepted[None], 0) == 0).to(sorted_tok.dtype)
    sorted_tok = tl.where(node > accepted, fill, sorted_tok)
    prefix, row = tl.load(PREFIX + b).to(tl.int64), tl.load(POOL + b).to(tl.int64)
    tl.store(W + b * 8 + node, ((2 << node) - 1) | (node << 8))
    tl.store(IDX + b * 8 + node, b * 8 + order)
    tl.store(POS + b * 8 + node, prefix + node)
    tl.debug_barrier()
    tl.store(TOK + b * 8 + node, sorted_tok)
    tl.store(PRED + b * 8 + node, sorted_pred)
    r2t = R2T + row * r2t_w + prefix + node
    slots = tl.load(r2t)
    tl.debug_barrier()
    tl.store(r2t, tl.gather(slots, order, 0))
    p = prefix + node
    tl.store(
        HIST + row * hist_w + p, sorted_tok.to(tl.int32), mask=(node > 0) & (p < hist_w)
    )


def walk(tree, tok, pred, prefix, rows, positions, r2t, hist):
    if tree.fallback:
        tok[:, 1:] = -1
    _walk[(tok.shape[0],)](
        tok,
        tree.words,
        pred,
        positions,
        prefix,
        rows,
        r2t,
        r2t.stride(0),
        hist,
        hist.stride(0),
        tree.path,
    )
    tree.done = tree.done or (torch.cuda.Event(), torch.cuda.Event())
    ev, tree.slot = tree.done[tree.slot], tree.slot ^ 1
    ev.record()
    return ev


@dataclass
class Tree:
    """A worker's (its attention backend's) [slots * 8] ancestor bits | depth << 8, walk's row order, fall_back.
    Sized by its request pool (a batch slot per pool row) at its first verify, before graph capture."""

    words: Optional[torch.Tensor] = None
    path: Optional[torch.Tensor] = None
    fallback: bool = not TREE_ON
    done: Optional[tuple] = None  # walk's read-done events, in turn
    slot: int = 0
    build, walk = build_tree, walk


def _attn_out(fb, rows, device):
    """try_attend's output: fb._attn_output where it fits (as FA3 fills it), else new."""
    out = fb._attn_output
    if (
        out is None
        or out.dtype != torch.bfloat16
        or out.device != device
        or out.numel() != rows * D
        or not out.is_contiguous()
        or out.data_ptr() % 16  # combine stores eight BF16 values at a time
    ):
        return torch.empty(rows // HQ, HQ, D, dtype=torch.bfloat16, device=device)
    return out.view(-1, HQ, D)
