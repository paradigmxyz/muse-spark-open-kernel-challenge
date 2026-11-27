# SPDX-License-Identifier: Apache-2.0
# Adapted from vjeux/okc-2026 f35a41e via muse-okc-submissions milestone 10.
# Copyright vjeux. Changes: standalone route bucket, runtime local offset.
import triton
import triton.language as tl


@triton.jit
def bucket(IDS, LID, POS, CNT, N, START, B: tl.constexpr,
           COUNTERS=None, NUM_COUNTERS: tl.constexpr = 0,
           IDS_ROW_STRIDE: tl.constexpr = 8):
    i = tl.program_id(0) * B + tl.arange(0, B)
    src = i + (i // 8) * (IDS_ROW_STRIDE - 8)
    e = tl.load(IDS + src, i < N, START + 32) - START
    valid = (i < N) & (e >= 0) & (e < 32)
    p = tl.atomic_add(
        CNT + tl.maximum(0, tl.minimum(e, 31)),
        1, mask=valid, sem="relaxed",
    )
    tl.store(LID + i, tl.where(valid, e, -1), i < N)
    tl.store(POS + i, tl.where(valid, p, -1), i < N)
    # This independent buffer is consumed only by later kernels. All bucket
    # CTAs finish before gather/native consumers may use the reset counters.
    # Counts/POS retain their original algorithm and separate initialization.
    if NUM_COUNTERS > 0:
        if tl.program_id(0) == 0:
            for start in tl.static_range(0, NUM_COUNTERS, B):
                c = start + tl.arange(0, B)
                tl.store(COUNTERS + c, 0, c < NUM_COUNTERS)
