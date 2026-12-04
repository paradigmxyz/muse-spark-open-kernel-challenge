# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Greedy DFlash alternate rows and compact, capture-stable FA3 metadata."""
import os

import torch

_STATS = [0, 0]
_TREE = None


def enabled():
    from sglang.srt.utils.muse_stack import allowed
    if not allowed("acc"):
        return False
    from sglang.srt.runtime_context import get_spec

    spec = get_spec()
    return (spec.speculative_algorithm == "DFLASH" and spec.speculative_num_draft_tokens == 16
            and os.environ.get("SGLANG_MUSE_ACC_TREE", "1") != "0"
            and os.environ.get("SGLANG_MUSE_ACC_BLOCK", "8") != "8")


def supported(runner, pre_backend=False):
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.configs.hybrid_arch import mambaish_config

    p = get_parallel()
    draft = getattr(runner.spec_aux_config.draft_model_config.hf_text_config, "dflash_config", {})
    if not (enabled() and draft.get("block_size") == 8 and draft.get("selector_rank", 0) > 0
            and not runner.model_config.is_encoder_decoder and not runner.model_config.model_is_mrope
            and not mambaish_config(runner.model_config)
            and (p.pp_size, p.attn_cp_size, p.attn_dcp_size) == (1, 1, 1) and not p.attn_dp_enabled):
        return False
    if pre_backend:
        return True
    backend = runner.attn_backend
    return (type(backend).__name__ == "FlashAttentionBackend" and backend.page_size == 1
            and not backend.use_mla and backend.local_attn_builder is None)


def set_mode(tree):
    global _TREE
    _TREE = tree


def status_text():
    from sglang.srt.utils.muse_stack import allowed
    if not allowed("acc"):
        return "acc=off(startup-test)"
    from sglang.srt.runtime_context import get_spec

    tree = enabled() if _TREE is None else _TREE
    block = 8 if tree else get_spec().speculative_num_draft_tokens
    return f"acc=on(block={block},tree={int(tree)},alt_hits={_STATS[0]},alt_calls={_STATS[1]})"


def mask(device):
    row = torch.arange(16, device=device)
    depth = torch.where(row < 8, row, row - 7)
    return ((row[None] < 8) & (row[None] < depth[:, None])) | (row[:, None] == row[None])


def metadata(backend, fb, in_capture=False):
    """Prefix cascade for full layers; at most W keys/query for SWA layers."""
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionMetadata
    from sglang.srt.mem_cache.kv_loc_plan import IdSpaceKind

    bs, device = fb.batch_size, fb.seq_lens.device
    cache = getattr(backend, "_acc_metadata", None)
    if cache is None:
        cache = backend._acc_metadata = {}
    if bs not in cache:
        def new(rows, cols, width):
            return FlashAttentionMetadata(
                cache_seqlens_int32=torch.zeros(rows, dtype=torch.int32, device=device),
                cu_seqlens_k=torch.zeros(rows + 1, dtype=torch.int32, device=device),
                cu_seqlens_q=torch.arange(0, rows * width + 1, width, dtype=torch.int32, device=device),
                page_table=torch.zeros((rows, cols), dtype=torch.int32, device=device),
                max_seq_len_q=width, max_seq_len_k=cols,
            )
        shared = getattr(backend, "target_verify_metadata", {})
        prefix = new(bs, 0, 16)
        if "page_table" in shared and shared["page_table"].shape[0] >= bs:
            prefix.page_table = shared["page_table"][:bs]
        else:
            prefix.page_table = torch.zeros((bs, backend.max_context_len), dtype=torch.int32, device=device)
        prefix.max_seq_len_k = backend.max_context_len
        prefix.swa_out_cache_loc = torch.zeros(bs * 16, dtype=torch.int64, device=device)
        suffix = new(bs * 16, 16, 1)
        if backend.has_swa:
            prefix.swa_spec_metadata = new(bs * 16, backend.sliding_window_size + 1, 1)
        cache[bs] = prefix, suffix
    prefix, suffix = cache[bs]
    lens = fb.seq_lens[:bs]
    req = fb.req_pool_indices[:bs]
    def physical(ids, kind):
        space = backend.kv_index_translator.space(kind)
        return (space.write(ids) if space is not None and space.write is not None else ids).int()
    def fill(m, lens, table):
        m.cache_seqlens_int32.copy_(lens)
        m.cu_seqlens_k[1:].copy_(lens.cumsum(0))
        m.page_table.copy_(table)
    col = torch.arange(backend.max_context_len, device=device)
    ids = backend.req_to_token[req[:, None], col[None]]
    ids = torch.where(col[None] < lens[:, None], ids, 0)
    fill(prefix, lens, physical(ids, IdSpaceKind.FULL))
    offsets = torch.arange(16, device=device)
    nodes = backend.req_to_token[req[:, None], lens[:, None] + offsets]
    allow = mask(device)
    order = torch.where(allow, offsets, offsets + 16).argsort(1)
    tail = nodes[:, None, :].expand(-1, 16, -1).gather(2, order[None].expand(bs, -1, -1))
    tail_lens = allow.sum(1).expand(bs, -1).reshape(-1).int()
    fill(suffix, tail_lens, physical(tail.reshape(-1, 16), IdSpaceKind.FULL))
    if backend.has_swa:
        m = prefix.swa_spec_metadata
        width = m.page_table.shape[1]
        depth = torch.where(offsets < 8, offsets, offsets - 7)
        start = (lens[:, None] + depth - width + 1).clamp_min(0)
        n_prefix = lens[:, None] - start
        c = torch.arange(width, device=device)
        positions = start[:, :, None] + c
        prefix_ids = backend.req_to_token[req[:, None, None], positions.clamp_max(backend.max_context_len - 1)]
        tail_col = (c - n_prefix[:, :, None]).clamp(0, 15)
        table = torch.where(c < n_prefix[:, :, None], prefix_ids, tail.gather(2, tail_col))
        fill(m, (n_prefix + allow.sum(1)).reshape(-1).int(), physical(table.reshape(-1, width), IdSpaceKind.SLIDING_WINDOW))
    if backend.has_swa:
        # A padded replay writes raw_bs * 16 ids; the padded rows write the sink, as stock.
        loc = None if in_capture else backend.kv_index_translator.write_ids(fb, IdSpaceKind.SLIDING_WINDOW)
        n = 0 if loc is None else loc.shape[0]
        prefix.swa_out_cache_loc[n:].zero_()
        if n:
            prefix.swa_out_cache_loc[:n].copy_(loc)
    else:
        prefix.swa_out_cache_loc = None
    backend.forward_metadata, backend.forward_metadata_spec_decode_expand = prefix, suffix
