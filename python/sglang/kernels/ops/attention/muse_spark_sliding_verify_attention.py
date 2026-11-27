"""Split-K partials that store new K/V, then a fixed-order combine, norm and gate."""

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import mul_rn_f32
from sglang.srt.runtime_context import get_buffer

FP8 = torch.float8_e4m3fn
# Tokens per verify request: with 8 query heads per KV head they fill a 64-row MMA tile.
Q_LEN = 8
TILE_N = 64
# Partials fit this many requests; larger batches keep the backend's attention.
MAX_BATCH = 64
# 4 warps at 128 registers per thread: a quarter of an SM's register file.
CTAS_PER_SM = 4
# 64-row partials of full-attention splits (70 MB): 66 x 2048 keys for 64 head slots.
FULL_PARTS = 66 * 64


class VerifyKV(NamedTuple):
    """A verify batch's KV cache, as FA3 reads it."""

    seq_lens: torch.Tensor  # prefix + Q_LEN per request
    page_table: torch.Tensor
    out_cache_loc: torch.Tensor  # slot 0: not stored
    k_cache: torch.Tensor
    v_cache: torch.Tensor


@triton.jit
def _to_e4m3(x):
    # Saturate, as the FP8 KV pool stores K and V.
    return tl.minimum(tl.maximum(x, -448.0), 448.0).to(tl.float8e4nv)


@triton.jit
def _qk_e4m3(ptr, pos_ptr, valid, cos_sin_ptr, eps, FULL: tl.constexpr):
    # RMSNorm, then interleaved RoPE if sliding (partner i ^ 1); rounded like FusedQKNorm.
    dims = tl.arange(0, 64)
    mask = valid[:, None]
    x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / 64.0 + eps)[:, None]
    x = (x * rstd).to(tl.bfloat16).to(tl.float32)
    if not FULL:
        partner = tl.load(ptr + ((dims ^ 1) - dims)[None, :], mask=mask, other=0.0)
        partner = (partner.to(tl.float32) * rstd).to(tl.bfloat16).to(tl.float32)
        pos = tl.load(pos_ptr, mask=valid, other=0)
        angle = pos.to(tl.int64)[:, None] * 64 + dims[None, :] // 2
        cos = tl.load(cos_sin_ptr + angle)
        sin = tl.load(cos_sin_ptr + angle + 32)
        even = (dims % 2 == 0)[None, :]
        x = tl.where(even, x * cos - partner * sin, partner * sin + x * cos)
        x = x.to(tl.bfloat16).to(tl.float32)
    return _to_e4m3(x)


@triton.jit
def _softmax_tile(
    q8, k, v, pos, end, row_start, row_max, row_sum, acc, scale, MASKED: tl.constexpr
):
    # P = 2^(s - max + 8): 2^8 keeps more small probabilities normal in FP16.
    scores = tl.dot(q8, tl.trans(k)) * scale
    if MASKED:
        visible = (pos[None, :] < end) & (pos[None, :] >= row_start[:, None])
        scores = tl.where(visible, scores, float("-inf"))
    new_max = tl.maximum(row_max, tl.max(scores, axis=1))
    alpha = tl.exp2(row_max - new_max)
    p = tl.exp2(scores - (new_max - 8.0)[:, None])
    row_sum = row_sum * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
    return new_max, row_sum, acc


@triton.jit
def _kv_offsets(table_row, pos, end, kv_head, H: tl.constexpr):
    slot = tl.load(table_row + pos, mask=pos < end, other=0).to(tl.int64)
    return (slot * (H * 64) + kv_head * 64)[:, None]


@triton.jit
def _load_kv(k_ptr, v_ptr, offsets, live):
    offsets += tl.arange(0, 64)[None, :]
    k = tl.load(k_ptr + offsets, mask=live[:, None], other=0.0)
    return k, tl.load(v_ptr + offsets, mask=live[:, None], other=0.0)


@triton.jit
def _attend_new(
    q8, k8, v8, new, valid, token, block_token, tree_ptr, scale, TREE: tl.constexpr
):
    scores = tl.dot(q8, tl.trans(k8)) * scale
    causal = valid[None, :] & (new[None, :] <= block_token[:, None])
    if TREE:
        # Bit j of a tree token's int32: token j of its request is an ancestor.
        ancestors = tl.load(tree_ptr + token)[:, None]
        is_self = new[None, :] == block_token[:, None]
        causal = (((ancestors >> new[None, :]) & 1) != 0) | is_self
    scores = tl.where(causal, scores, float("-inf"))
    row_max = tl.max(scores, axis=1)
    p = tl.exp2(scores - (row_max - 8.0)[:, None])
    return row_max, tl.sum(p, axis=1), tl.dot(p.to(tl.float16), v8.to(tl.float16))


@triton.jit
def _step_chunk(seq_lens_ptr, batch, chunk, wave, Q_LEN: tl.constexpr, H: tl.constexpr):
    # Keys per split: `chunk`, or up to 4096 if that fits all CTAs in one wave.
    i = tl.arange(0, 64)  # MAX_BATCH
    lens = tl.load(seq_lens_ptr + i, mask=i < batch, other=Q_LEN)
    keys = tl.sum(tl.maximum(lens - Q_LEN, 0))
    fit = tl.cdiv(tl.cdiv(keys, tl.maximum(wave // H - 2 * batch, 1)), 64) * 64
    return tl.where(fit <= 4096, tl.maximum(chunk, fit), chunk)


# Eager page tables change width between batches: no recompile for their stride.
@triton.jit(do_not_specialize=["table_stride", "chunk", "wave"])
def _verify_attention_kernel(
    qkv_ptr,
    positions_ptr,
    cos_sin_ptr,
    seq_lens_ptr,
    table_ptr,
    loc_ptr,
    k_ptr,
    v_ptr,
    acc_ptr,
    sum_ptr,
    tree_ptr,
    table_stride,
    count_ptr,
    chunk,
    wave,
    scale,
    eps,
    Q_LEN: tl.constexpr,
    HQ: tl.constexpr,
    H: tl.constexpr,
    WINDOW: tl.constexpr,
    TILE_N: tl.constexpr,
    TILES: tl.constexpr,
    ROW_SPLITS: tl.constexpr,
    STAGES: tl.constexpr,
    TREE: tl.constexpr,
    PLAN: tl.constexpr,
):
    """A sliding layer's split s attends to TILES key tiles of the window; a full layer's
    (WINDOW 0, no RoPE), to keys [s * chunk, (s + 1) * chunk)."""
    FULL: tl.constexpr = WINDOW == 0
    if not FULL:
        # PDL: wait for qkv's producer, then let the combine launch early.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    # Full layers: a split's KV heads are adjacent CTAs, so each slot row loads at once.
    KV: tl.constexpr = H if FULL else 1
    split = tl.program_id(0) // KV
    head_slot = tl.program_id(1) // ROW_SPLITS * KV + tl.program_id(0) % KV
    row_group = tl.program_id(1) % ROW_SPLITS
    parts = tl.num_programs(0) // KV
    GQA: tl.constexpr = HQ // H
    ROWS: tl.constexpr = GQA * Q_LEN // ROW_SPLITS
    WIDTH: tl.constexpr = (2 * HQ + 2 * H) * 64
    b = head_slot // H
    kv_head = head_slot % H
    # Positions stay 32-bit: 64-bit ones spill on sm90.
    prefix = tl.load(seq_lens_ptr + b) - Q_LEN
    if FULL:
        if PLAN:
            chunk = _step_chunk(seq_lens_ptr, tl.num_programs(1), chunk, wave, Q_LEN, H)
        start = split * chunk
        end = tl.minimum(start + chunk, prefix)
        # PDL as in a sliding layer; CTAs without keys skip the wait and store nothing.
        live = (split == parts - 1) | (start < end)
    else:
        start = tl.maximum(prefix - (WINDOW - 1), 0) + split * (TILE_N * TILES)
        start = tl.minimum(start, prefix)
        end = tl.minimum(start + TILE_N * TILES, prefix)
        live = True  # the combine adds every split's partial
    if live:
        if FULL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        dims = tl.arange(0, 64)
        rows = tl.arange(0, ROWS)
        block_token = row_group * (Q_LEN // ROW_SPLITS) + rows // GQA
        token = (b * Q_LEN + block_token).to(tl.int64)
        table_row = table_ptr + b.to(tl.int64) * table_stride
        if not FULL:
            depth = block_token
            if TREE:
                depth = tl.load(positions_ptr + token).to(tl.int32) - prefix
            row_start = tl.maximum(prefix + depth - (WINDOW - 1), 0)  # per query row
            latest_row_start = tl.maximum(prefix + Q_LEN - WINDOW, 0)
            key_pos = start + tl.arange(0, TILE_N)
            offsets = _kv_offsets(table_row, key_pos, end, kv_head, H)
            k_next, v_next = _load_kv(k_ptr, v_ptr, offsets, key_pos < end)
            if TILES > 1:
                offsets_next = _kv_offsets(table_row, key_pos + TILE_N, end, kv_head, H)

        q_heads = (kv_head * GQA + rows % GQA)[:, None] * 64 + dims[None, :]
        q_ptr = qkv_ptr + token[:, None] * WIDTH + q_heads
        q8 = _qk_e4m3(q_ptr, positions_ptr + token, rows < ROWS, cos_sin_ptr, eps, FULL)

        row_max = tl.full([ROWS], -1e30, tl.float32)
        row_sum = tl.zeros([ROWS], tl.float32)
        acc = tl.zeros([ROWS, 64], tl.float32)
        if split == parts - 1:
            # Last split: store the new K/V, attend to it padded to 16 MMA rows.
            new = tl.arange(0, 16)
            valid = new < Q_LEN
            new_token = (b * Q_LEN + new).to(tl.int64)
            k_new = qkv_ptr + new_token[:, None] * WIDTH + (HQ + kv_head) * 64
            k_new += dims[None, :]
            k8 = _qk_e4m3(
                k_new, positions_ptr + new_token, valid, cos_sin_ptr, eps, FULL
            )
            v_new = tl.load(k_new + H * 64, mask=valid[:, None], other=0.0)
            v8 = _to_e4m3(v_new.to(tl.float32))
            loc = tl.load(loc_ptr + new_token, mask=valid, other=0).to(tl.int64)
            dst = (loc * (H * 64) + kv_head * 64)[:, None] + dims[None, :]
            store = (valid & (loc != 0) & (row_group == 0))[:, None]
            tl.store(k_ptr + dst, k8, mask=store)
            tl.store(v_ptr + dst, v8, mask=store)
            row_max, row_sum, acc = _attend_new(
                q8, k8, v8, new, valid, token, block_token, tree_ptr, scale, TREE
            )

        if FULL:
            # The last split has no keys: its range is empty.
            tiles_end = start + tl.maximum(end - start, 0) // TILE_N * TILE_N
            for tile in tl.range(start, tiles_end, TILE_N, num_stages=STAGES):
                pos = tile + tl.arange(0, TILE_N)
                offsets = _kv_offsets(table_row, pos, end, kv_head, H) + dims[None, :]
                k = tl.load(k_ptr + offsets, eviction_policy="evict_first")
                v = tl.load(v_ptr + offsets, eviction_policy="evict_first")
                # Every query row sees the prefix: no mask. The scale rides the exp2.
                scores = tl.dot(q8, tl.trans(k))
                new_max = tl.maximum(row_max, tl.max(scores, axis=1) * scale)
                # No CTA-wide test: alpha is exactly 1 (bits kept) where the max held.
                alpha = tl.exp2(row_max - new_max)
                row_sum = mul_rn_f32(row_sum, alpha)
                acc *= alpha[:, None]
                p = tl.exp2(scores * scale - (new_max - 8.0)[:, None])
                row_sum += tl.sum(p, axis=1)
                acc = tl.dot(p.to(tl.float16), v.to(tl.float16), acc)
                row_max = new_max
            if tiles_end < end:
                pos = tiles_end + tl.arange(0, TILE_N)
                offsets = _kv_offsets(table_row, pos, end, kv_head, H)
                k, v = _load_kv(k_ptr, v_ptr, offsets, pos < end)
                row_max, row_sum, acc = _softmax_tile(
                    q8, k, v, pos, end, rows * 0, row_max, row_sum, acc, scale, True
                )
        elif start < end:
            for it in tl.static_range(TILES):
                k = k_next
                v = v_next
                pos = key_pos + it * TILE_N
                if it + 1 < TILES:
                    next_live = pos + TILE_N < end
                    k_next, v_next = _load_kv(k_ptr, v_ptr, offsets_next, next_live)
                    if it + 2 < TILES:
                        offsets_next = _kv_offsets(
                            table_row, pos + 2 * TILE_N, end, kv_head, H
                        )
                tile_start = start + it * TILE_N
                # Tiles every query row sees in full skip the mask.
                if (tile_start >= latest_row_start) & (tile_start + TILE_N <= end):
                    row_max, row_sum, acc = _softmax_tile(
                        q8, k, v, pos, end, row_start, row_max, row_sum, acc, scale, False
                    )
                else:
                    row_max, row_sum, acc = _softmax_tile(
                        q8, k, v, pos, end, row_start, row_max, row_sum, acc, scale, True
                    )

        # Common base 2^(s - 16): the combine only adds; capped to stay finite in FP32.
        to_ref = tl.exp2(tl.minimum(row_max - 24.0, 100.0))
        part = (head_slot * parts + split).to(tl.int64) * (GQA * Q_LEN)
        part += row_group * ROWS + rows
        # A full layer's partials stay in L2 for its combine.
        EVICT: tl.constexpr = "evict_last" if FULL else ""
        acc_offsets = part[:, None] * 64 + dims[None, :]
        tl.store(acc_ptr + acc_offsets, acc * to_ref[:, None], eviction_policy=EVICT)
        tl.store(sum_ptr + part, row_sum * to_ref, eviction_policy=EVICT)
        if FULL and not PLAN:
            # Count in on the head slot once every thread's stores are done.
            tl.debug_barrier()
            tl.atomic_add(count_ptr + head_slot, 1, sem="release", scope="gpu")


@triton.jit
def _load_parts(
    acc_ptr, sum_ptr, first, count, rows, PART_ROWS: tl.constexpr, CHUNK: tl.constexpr
):
    parts = tl.arange(0, CHUNK)
    part = (first + parts).to(tl.int64)[:, None] * PART_ROWS + rows[None, :]
    live = (parts < count)[:, None]
    sums = tl.load(sum_ptr + part, mask=live, other=0.0)
    acc_offsets = part[:, :, None] * 64 + tl.arange(0, 64)[None, None, :]
    return sums, tl.load(acc_ptr + acc_offsets, mask=live[:, :, None], other=0.0)


@triton.jit(do_not_specialize=["chunk", "full_parts", "wave"])
def _combine_kernel(
    qkv_ptr,
    out_ptr,
    acc_ptr,
    sum_ptr,
    count_ptr,
    seq_lens_ptr,
    chunk,
    full_parts,
    wave,
    eps,
    Q_LEN: tl.constexpr,
    HQ: tl.constexpr,
    H: tl.constexpr,
    PARTS: tl.constexpr,
    ROWS: tl.constexpr,
    CHUNK: tl.constexpr,
    FULL: tl.constexpr,
    PLAN: tl.constexpr,
):
    """out = rmsnorm(sum(acc) / sum(row_sum)) * sigmoid(gate), in a fixed order."""
    # CTAs start head slot by head slot, in the order attention finishes them.
    head_slot = tl.program_id(1)
    GQA: tl.constexpr = HQ // H
    b = head_slot // H
    kv_head = head_slot % H
    dims = tl.arange(0, 64)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = (b * Q_LEN + rows // GQA).to(tl.int64)
    heads = (kv_head * GQA + rows % GQA)[:, None] * 64 + dims[None, :]
    gate_offsets = token[:, None] * (2 * HQ + 2 * H) * 64 + (HQ + 2 * H) * 64 + heads
    gate = tl.load(qkv_ptr + gate_offsets)
    if FULL:
        if PLAN:
            chunk = _step_chunk(seq_lens_ptr, tl.num_programs(1) // H, chunk, wave, Q_LEN, H)
        splits = tl.cdiv(tl.load(seq_lens_ptr + b) - Q_LEN, chunk)
    count = count_ptr + head_slot
    if FULL and not PLAN:
        # Past one wave, wait for this head slot's partials only, under attention's last
        # wave. PDL starts this grid once all attention CTAs have: none is held back.
        while tl.atomic_add(count, 0, sem="acquire", scope="gpu") <= splits:
            pass
        tl.debug_barrier()
    else:
        # Only the partials wait for the attention kernel.
        tl.extra.cuda.gdc_wait()
    if FULL:
        # New tokens' partial, then the prefix splits'; later splits stored none.
        first = head_slot * full_parts
        sums, accs = _load_parts(
            acc_ptr, sum_ptr, first + full_parts - 1, 1, rows, GQA * Q_LEN, 1
        )
        total, o = tl.sum(sums, 0), tl.sum(accs, 0)
        # Each group of partials loads while the previous one adds, in the same order.
        sums, accs = _load_parts(
            acc_ptr, sum_ptr, first, splits, rows, GQA * Q_LEN, CHUNK
        )
        for s in range(CHUNK, splits + CHUNK, CHUNK):
            more = _load_parts(
                acc_ptr, sum_ptr, first + s, splits - s, rows, GQA * Q_LEN, CHUNK
            )
            total += tl.sum(sums, 0)
            o += tl.sum(accs, 0)
            sums, accs = more
    else:
        sums, accs = _load_parts(
            acc_ptr, sum_ptr, head_slot * PARTS, PARTS, rows, GQA * Q_LEN, CHUNK
        )
        total, o = tl.sum(sums, 0), tl.sum(accs, 0)
    o /= tl.where(total > 0, total, 1.0)[:, None]
    o *= tl.rsqrt(tl.sum(o * o, axis=1) / 64.0 + eps)[:, None]
    o *= tl.sigmoid(gate.to(tl.float32))
    tl.store(out_ptr + token[:, None] * (HQ * 64) + heads, o.to(tl.bfloat16))
    if FULL and not PLAN:
        # The last one out zeroes the count; all exit after the attention grid.
        if tl.atomic_add(count, 1, sem="relaxed", scope="gpu") == splits + 64 // ROWS:
            tl.atomic_xchg(count, 0, sem="relaxed", scope="gpu")
        tl.extra.cuda.gdc_wait()


def launch_config(batch, kv_heads, window, wave) -> tuple[dict, dict]:
    """Thresholds measured on H200; wave: CTAs per wave."""
    row_splits = 2 if batch <= 3 else 1
    ctas = batch * kv_heads * row_splits
    tiles = 1 if batch <= 4 else 2 if batch <= 10 else 4
    splits = triton.cdiv(window - 1, TILE_N * tiles)
    while splits > 1 and splits * ctas > wave:
        tiles *= 2
        splits = triton.cdiv(window - 1, TILE_N * tiles)
    new_split = int(splits == 1 or (splits + 1) * ctas <= wave)
    # A combine CTA loads up to 8K FP32 partials (64 registers per thread at 4 warps).
    chunk = triton.next_power_of_2(splits + new_split)
    if row_splits > 1:
        rows = max(1, 8192 // (64 * chunk))
    else:
        chunk = max(chunk, 32)
        # Past 32 parts, 8 rows would load 32K FP32 partials per CTA: take 2.
        rows = 8 if chunk <= 32 else 2
    # PARTS: splits of TILES key tiles + new_split; ROW_SPLITS: CTAs per KV head.
    sliding = dict(TILES=tiles, ROW_SPLITS=row_splits, STAGES=1, PLAN=False)
    return sliding, dict(PARTS=splits + new_split, ROWS=rows, CHUNK=chunk)


def fused_attention(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: Optional[torch.Tensor],
    view: VerifyKV,
    num_heads: int,
    num_kv_heads: int,
    window: int,
    scale: float,
    eps: float,
    tree: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gated verify attention; stores the new K/V in `view`.
    `window`: keys a query sees, itself included (0: all, no RoPE);
    `tree`: per-token ancestor bits, with positions prefix + depth."""
    batch = qkv.shape[0] // Q_LEN
    device = qkv.device
    head_slots = batch * num_kv_heads
    wave = CTAS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count
    # One wave of CTAs, two parts per head slot, or the full splits; layers share it.
    num_rows = 64 * max(wave, 2 * MAX_BATCH * num_kv_heads, FULL_PARTS)
    acc, sums, counts = get_buffer(
        f"muse_spark_verify_partials_{device}_{num_kv_heads}",
        lambda: (
            qkv.new_empty(num_rows * 64, dtype=torch.float32),
            qkv.new_empty(num_rows, dtype=torch.float32),
            # Per head slot: partials in, then combine CTAs out (full layers past a wave).
            qkv.new_zeros(MAX_BATCH * num_kv_heads, dtype=torch.int32),
        ),
    )
    heads = dict(Q_LEN=Q_LEN, HQ=num_heads, H=num_kv_heads)
    scale *= 1.4426950408889634  # log2(e): the kernels use exp2
    if window == 0:
        width = view.page_table.shape[1]
        # Keys per split (measured on H200), lengthened until partials fit FULL_PARTS.
        chunk = 512 if batch <= 2 else 1024 if batch <= 10 else 2048
        splits = FULL_PARTS // head_slots - 1  # last part: new tokens
        chunk = max(chunk, triton.cdiv(width, splits * TILE_N) * TILE_N)
        plan = batch <= 10  # at long contexts larger batches never fit one wave
        full_parts = triton.cdiv(width, chunk) + 1
        grid = (full_parts * num_kv_heads, batch)
        # STAGES measured on H200: 3-4 idle 10-20 % of HBM; 7 pays only past one wave.
        attend = dict(TILES=1, ROW_SPLITS=1, STAGES=5 if plan else 7, PLAN=plan)
        # 8K FP32 partials per load, as in launch_config.
        combine = dict(PARTS=0, ROWS=4 if plan else 8, CHUNK=32 if plan else 16)
    else:
        attend, combine = launch_config(batch, num_kv_heads, window, wave)
        chunk = full_parts = plan = 0
        grid = (combine["PARTS"], head_slots * attend["ROW_SPLITS"])
    launch = dict(launch_pdl=True, num_warps=4)
    meta = dict(WINDOW=window, TILE_N=TILE_N, TREE=tree is not None, **attend, **heads)
    io = (qkv, positions, cos_sin_cache, *view, acc, sums)
    seqs = view.seq_lens if tree is None else tree
    rest = (seqs, view.page_table.stride(0), counts, chunk, wave, scale, eps)
    _verify_attention_kernel[grid](*io, *rest, **meta, maxnreg=128, **launch)
    out = qkv.new_empty(qkv.shape[0], num_heads * 64)
    args = qkv, out, acc, sums, counts, view.seq_lens, chunk, full_parts, wave, eps
    _combine_kernel[(64 // combine["ROWS"], head_slots)](
        *args, FULL=window == 0, PLAN=plan, **launch, **heads, **combine
    )
    return out
