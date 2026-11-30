"""Routing and elementwise kernels for bounded Hopper prefill experts."""

import triton
import triton.language as tl


@triton.jit
def _count_routes(
    ids,
    local_ids,
    routes,
    counts,
    M,
    TOPK: tl.constexpr,
    START: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = route < M * TOPK
    raw = tl.load(ids + route, active, other=-1)
    valid = active & (raw >= START) & (raw < START + EXPERTS)

    expert = (tl.where(valid, raw, START) - START).to(tl.int32)
    position = tl.atomic_add(counts + expert, 1, valid, sem="relaxed")


    tl.store(routes + expert * M + position, route, valid & (position < M))
    tl.store(local_ids + route, tl.where(valid, expert, -1), active)


@triton.jit
def _decode_wave_tiled(
    words,
    scales,
    hot_experts,
    bank,
    first,
    WAVE: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    TILE_ROWS: tl.constexpr = 64
    TILE_COLS: tl.constexpr = BLOCK // TILE_ROWS
    K_GROUPS: tl.constexpr = TILE_COLS // 16
    TILES_K: tl.constexpr = K // TILE_COLS
    TILES: tl.constexpr = N // TILE_ROWS * TILES_K
    tl.static_assert(N % TILE_ROWS == 0 and K % TILE_COLS == 0)

    slots = tl.arange(0, WAVE)
    listed = tl.load(hot_experts + first + slots)
    active_count = tl.sum((listed >= 0).to(tl.int32))
    for work in range(tl.program_id(0), active_count * TILES, tl.num_programs(0)):
        slot = work // TILES
        expert = tl.sum(tl.where(slots == slot, listed, 0))
        tile = work % TILES
        n_block = tile // TILES_K
        k_start = tile % TILES_K * TILE_COLS
        k_groups = k_start // 16 + tl.arange(0, K_GROUPS)

        packed = tl.load(
            words
            + expert * (N * K // 8)
            + k_groups[:, None] * (N * 2)
            + n_block * 128
            + tl.arange(0, 128)[None, :]
        ).to(tl.uint32)
        codes = (packed[:, :, None] >> (tl.arange(0, 8)[None, None, :] * 4)) & 15


        codes = tl.reshape(codes, (K_GROUPS, 8, 4, 4, 2, 2, 2))
        codes = tl.reshape(tl.permute(codes, (3, 5, 1, 0, 6, 2, 4)), (64, K_GROUPS, 16))

        scale_bytes = tl.load(
            scales
            + expert * (N * K // 16)
            + k_groups[:, None] * N
            + n_block * 64
            + tl.arange(0, 64)[None, :]
        ).to(tl.uint32)

        scale_bytes = tl.reshape(scale_bytes, (K_GROUPS, 8, 2, 2, 2))
        scale_bytes = tl.reshape(
            tl.permute(scale_bytes, (2, 4, 3, 1, 0)), (64, K_GROUPS)
        )
        code_bits = ((codes & 8) << 12) | ((codes & 7) << 6)
        scale_bits = ((scale_bytes & 128) << 7) | ((scale_bytes & 127) << 4)
        code_values = code_bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        scale_values = scale_bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        values = code_values.to(tl.float32) * scale_values[:, :, None].to(tl.float32)
        values = tl.reshape(values, (TILE_ROWS, TILE_COLS)).to(tl.bfloat16)
        rows = n_block * TILE_ROWS + tl.arange(0, TILE_ROWS)
        cols = k_start + tl.arange(0, TILE_COLS)
        tl.store(bank + slot * N * K + rows[:, None] * K + cols[None, :], values)


@triton.jit
def _gather_wave(
    x,
    wave_routes,
    gathered,
    ends,
    WAVE: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.cdiv(tl.load(ends + WAVE - 1), ALIGNMENT) * ALIGNMENT
    for start in range(tl.program_id(0) * BLOCK, rows * H, tl.num_programs(0) * BLOCK):
        offset = start + tl.arange(0, BLOCK)
        row, column = offset // H, offset % H
        route = tl.load(wave_routes + row, row < rows, other=-1)
        value = tl.load(
            x + route // TOPK * H + column,
            (row < rows) & (route >= 0),
            other=0,
        )


        tl.store(gathered + offset, value, offset < rows * H)


@triton.jit
def _silu_mul(gate, up):

    exp_neg = tl.inline_asm_elementwise(
        "{ mul.ftz.f32 $0, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 $0, $0; }",
        "=f,f",
        [gate],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    silu = tl.inline_asm_elementwise(
        "div.approx.ftz.f32 $0, $1, $2;",
        "=f,f,f",
        [gate, 1.0 + exp_neg],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return tl.inline_asm_elementwise(
        "mul.ftz.f32 $0, $1, $2;",
        "=f,f,f",
        [silu, up],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _scatter_fc2(
    values,
    wave_routes,
    local_ids,
    global_scales,
    slots,
    ends,
    WAVE: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.cdiv(tl.load(ends + WAVE - 1), ALIGNMENT) * ALIGNMENT
    for start in range(tl.program_id(0) * BLOCK, rows * H, tl.num_programs(0) * BLOCK):
        offset = start + tl.arange(0, BLOCK)
        row, column = offset // H, offset % H
        route = tl.load(wave_routes + row, row < rows, other=-1)
        valid = (offset < rows * H) & (route >= 0)
        expert = tl.load(local_ids + route, valid, other=0)
        scale = tl.load(global_scales + expert, valid, other=0).to(tl.float32)
        value = tl.load(values + offset, valid, other=0).to(tl.float32)
        tl.store(slots + route * H + column, value * scale, valid)


@triton.jit
def _partition_counts(
    counts,
    hot_counts,
    hot_experts,
    threshold,
    M,
    EXPERTS: tl.constexpr,
):
    expert = tl.arange(0, EXPERTS)
    count = tl.load(counts + expert, expert < EXPERTS, other=0)
    hot = (count >= threshold) & (count <= M)
    tl.store(hot_counts + expert, tl.where(hot, count, 0), expert < EXPERTS)

    rank = tl.cumsum(hot.to(tl.int32)) - 1
    owner = hot[None, :] & (rank[None, :] == expert[:, None])
    listed = tl.sum(tl.where(owner, expert[None, :] + 1, 0), axis=1) - 1
    tl.store(hot_experts + expert, listed, expert < EXPERTS)


@triton.jit
def _cold_ids(local_ids, hot_counts, cold_ids, ROUTES, BLOCK: tl.constexpr):
    route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = route < ROUTES
    expert = tl.load(local_ids + route, valid, other=-1)
    hot = tl.load(hot_counts + expert, valid & (expert >= 0), other=0) > 0
    tl.store(cold_ids + route, tl.where(hot, -1, expert), valid)


@triton.jit
def _scale_silu_wave(
    values,
    wave_routes,
    local_ids,
    global_scales,
    activation,
    ends,
    WAVE: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    I: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.cdiv(tl.load(ends + WAVE - 1), ALIGNMENT) * ALIGNMENT
    for start in range(tl.program_id(0) * BLOCK, rows * I, tl.num_programs(0) * BLOCK):
        offset = start + tl.arange(0, BLOCK)
        row, column = offset // I, offset % I
        route = tl.load(wave_routes + row, row < rows, other=-1)
        valid = (offset < rows * I) & (route >= 0)
        expert = tl.load(local_ids + route, valid, other=0)
        scale = tl.load(global_scales + expert, valid, other=0).to(tl.float32)
        gate = tl.load(values + row * I * 2 + column, valid, other=0).to(tl.float32)
        up = tl.load(values + row * I * 2 + I + column, valid, other=0).to(tl.float32)
        gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
        up = (up * scale).to(tl.bfloat16).to(tl.float32)
        result = _silu_mul(gate, up)

        tl.store(activation + offset, result, offset < rows * I)


@triton.jit
def _all_wave_routes(
    routes,
    counts,
    hot_experts,
    wave_routes,
    wave_ends,
    M,
    ROWS,
    ALIGNMENT: tl.constexpr,
    WAVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    wave = tl.program_id(0)
    block = tl.program_id(1)
    slots = tl.arange(0, WAVE)
    experts = tl.load(hot_experts + wave * WAVE + slots)
    count = tl.load(counts + experts, experts >= 0, other=0)
    padded = tl.cdiv(count, ALIGNMENT) * ALIGNMENT
    begin = tl.cumsum(padded) - padded
    logical_end = begin + count
    if block == 0:
        tl.store(wave_ends + wave * WAVE + slots, logical_end)
    row = block * BLOCK + tl.arange(0, BLOCK)
    inside = (row[:, None] >= begin[None, :]) & (row[:, None] < logical_end[None, :])
    owner = tl.sum(tl.where(inside, experts[None, :], 0), axis=1)
    start = tl.sum(tl.where(inside, begin[None, :], 0), axis=1)
    valid = (row < ROWS) & (tl.sum(inside.to(tl.int32), axis=1) > 0)
    route = tl.load(routes + owner * M + row - start, valid, other=-1)
    tl.store(wave_routes + wave * ROWS + row, route, row < ROWS)
