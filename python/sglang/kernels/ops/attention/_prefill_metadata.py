"""Triton implementation; imported only when the ordinary EXTEND gate passes."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "map_size", "width", "batch"])
def _prefill_metadata_kernel(
    TABLE,
    REQ,
    SEQ,
    EXT,
    MAP,
    FULL,
    SWA,
    CACHE,
    CU_K,
    CU_Q,
    table_row_stride: tl.constexpr,
    table_col_stride: tl.constexpr,
    req_stride: tl.constexpr,
    seq_stride: tl.constexpr,
    ext_stride: tl.constexpr,
    cache_stride: tl.constexpr,
    map_stride: tl.constexpr,
    rows,
    map_size,
    width,
    batch,
    HAS_SWA: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
    WRITE_CACHE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    # One CTA owns the small integer scans. No cross-CTA consumer/barrier.
    if row == 0 and tile == 0:
        pk = tl.full((), 0, tl.int64)
        pq = tl.full((), 0, tl.int64)
        for i in range(batch):
            s = tl.load(SEQ + i * seq_stride).to(tl.int64)
            tl.store(CU_K + i, pk.to(tl.int32))
            if WRITE_CACHE:
                tl.store(CACHE + i * cache_stride, s.to(tl.int32))
            pk += s
            if HAS_PREFIX:
                e = tl.load(EXT + i * ext_stride).to(tl.int64)
                tl.store(CU_Q + i, pq.to(tl.int32))
                pq += e
        tl.store(CU_K + batch, pk.to(tl.int32))
        if HAS_PREFIX:
            tl.store(CU_Q + batch, pq.to(tl.int32))

    req = tl.load(REQ + row * req_stride).to(tl.int64)
    tl.device_assert((req >= -rows) & (req < rows), "request index out of bounds")
    req = tl.where(req < 0, req + rows, req)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    live = col < width
    ids = tl.load(
        TABLE + req * table_row_stride + col.to(tl.int64) * table_col_stride, live, 0
    )
    out = row.to(tl.int64) * width + col
    tl.store(FULL + out, ids, live)
    if HAS_SWA:
        index = ids.to(tl.int64)
        tl.device_assert(
            ~live | ((index >= -map_size) & (index < map_size)),
            "SWA index out of bounds",
        )
        index = tl.where(index < 0, index + map_size, index)
        translated = tl.load(MAP + index * map_stride, live, 0)
        tl.store(SWA + out, translated.to(tl.int32), live)
