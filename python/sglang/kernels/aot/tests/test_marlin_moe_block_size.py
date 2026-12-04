"""Block-size choice of the Marlin MoE GEMM (fused_marlin_moe.marlin_moe_block_size_m)
with and without expert parallelism. Pure Python, no device."""

import pytest

from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
    MARLIN_MOE_BLOCK_SIZE_M_CANDIDATES,
    marlin_moe_block_size_m,
)


def _local_rule(num_tokens, topk, num_local_experts):
    """The rule that does not know about expert parallelism."""
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * topk / num_local_experts / block_size_m < 0.9:
            break
    return block_size_m


@pytest.mark.parametrize(
    "num_tokens, topk, num_experts, expected",
    [
        (1, 8, 32, 8),  # single-token decode: 0.25 rows per expert
        (8, 8, 32, 8),  # 2 rows per expert
        (32, 8, 32, 16),  # 8 rows per expert fill a block of 8, take 16
        (128, 8, 32, 48),  # 32 rows per expert
        (256, 8, 32, 64),  # 64 rows per expert and beyond: largest block
        (4096, 8, 32, 64),
    ],
)
def test_block_follows_rows_per_expert(num_tokens, topk, num_experts, expected):
    assert marlin_moe_block_size_m(num_tokens, topk, num_experts) == expected


@pytest.mark.parametrize("num_local_experts", [8, 32, 60, 256])
def test_no_expert_parallel_keeps_the_local_rule(num_local_experts):
    for num_tokens in range(1, 2049):
        expected = _local_rule(num_tokens, 8, num_local_experts)
        assert marlin_moe_block_size_m(num_tokens, 8, num_local_experts) == expected
        # A global count that does not exceed the local one is not EP.
        assert (
            marlin_moe_block_size_m(num_tokens, 8, num_local_experts, num_local_experts)
            == expected
        )


def test_expert_parallel_counts_global_experts_with_headroom():
    # 256 experts served by 8 ranks of 32, top-8. Each rank sees ~1/8 of the
    # batch's routes: 8 rows per local expert at 256 tokens (block 32 with the
    # 2x skew headroom), 4 at 128 tokens (block 16), where the local rule
    # takes 64 / 48. At 32 and 8 tokens the local rule's block stands.
    picks = [marlin_moe_block_size_m(n, 8, 32, 256) for n in (8, 32, 128, 256)]
    assert picks == [8, 16, 16, 32]
    assert [_local_rule(n, 8, 32) for n in (8, 32, 128, 256)] == [8, 16, 48, 64]


@pytest.mark.parametrize(
    "num_local_experts, ep_size", [(32, 8), (64, 4), (128, 2), (60, 2), (30, 3)]
)
def test_expert_parallel_never_grows_the_block(num_local_experts, ep_size):
    global_num_experts = num_local_experts * ep_size
    for num_tokens in range(1, 2049):
        block_size_m = marlin_moe_block_size_m(
            num_tokens, 8, num_local_experts, global_num_experts
        )
        assert block_size_m in MARLIN_MOE_BLOCK_SIZE_M_CANDIDATES
        assert block_size_m <= _local_rule(num_tokens, 8, num_local_experts)


def test_expert_parallel_estimate_does_not_pick_the_8_row_block():
    # The global estimate alone is 2 rows at 32 tokens (block 8); the busy
    # experts carry several times that, so it stops at 16. Where the local
    # rule already takes the 8-row block, that block stays.
    assert marlin_moe_block_size_m(32, 8, 32, 256) == 16
    assert marlin_moe_block_size_m(8, 8, 32, 256) == 8
    assert marlin_moe_block_size_m(1, 8, 32, 256) == 8


def test_candidates_are_ascending():
    assert list(MARLIN_MOE_BLOCK_SIZE_M_CANDIDATES) == sorted(
        MARLIN_MOE_BLOCK_SIZE_M_CANDIDATES
    )
