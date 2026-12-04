"""Expert-parallel id mapping of the Muse Spark NVFP4 Marlin MoE
(muse_spark_fp4_moe._local_expert_map / _local_expert_ids): a single gather
through the layer's table must map routed expert ids like the dispatcher's
_map_topk_ids_to_local_experts, the -1 drop sentinel of padded rows included,
and a table without the trailing entry must still map correctly. CPU only."""

import pytest
import torch

from sglang.srt.layers.moe.token_dispatcher.standard import (
    _map_topk_ids_to_local_experts,
)
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
    _local_expert_ids,
    _local_expert_map,
)


@pytest.mark.parametrize(
    "num_experts, num_local_experts, local_expert_offset",
    [(256, 32, 0), (256, 32, 96), (256, 32, 224), (8, 2, 6), (4, 1, 3)],
)
def test_one_gather_maps_like_the_dispatcher(
    num_experts, num_local_experts, local_expert_offset
):
    table = _local_expert_map(num_experts, num_local_experts, local_expert_offset)
    assert table.dtype == torch.int32
    assert table.shape == (num_experts + 1,)
    # Every id the router emits: -1 for a padded row, then each expert.
    topk_ids = torch.arange(-1, num_experts, dtype=torch.int32).view(-1, 1)
    expected = _map_topk_ids_to_local_experts(topk_ids, table[:num_experts])
    assert torch.equal(table[topk_ids], expected)  # the gather alone
    mapped = _local_expert_ids(topk_ids, table, num_experts)
    assert mapped.dtype == torch.int32
    assert torch.equal(mapped, expected)
    local = mapped[mapped >= 0]
    assert torch.equal(local, torch.arange(num_local_experts, dtype=torch.int32))


@pytest.mark.parametrize(
    "expert_map",
    [
        [-1, -1, 0, 1],  # one entry per expert, set by hand: nothing for -1 to index
        [-1, -1, 0, 1, -1],  # what _local_expert_map(4, 2, 2) builds
    ],
)
def test_local_ids_with_and_without_the_trailing_entry(expert_map):
    table = torch.tensor(expert_map, dtype=torch.int32)
    topk_ids = torch.tensor([[2, 3], [3, -1], [0, 2], [-1, -1]], dtype=torch.int32)
    expected = torch.tensor([[0, 1], [1, -1], [-1, 0], [-1, -1]], dtype=torch.int32)
    mapped = _local_expert_ids(topk_ids, table, num_experts=4)
    assert mapped.dtype == torch.int32
    assert torch.equal(mapped, expected)
    assert _local_expert_map(4, 2, 2).tolist() == [-1, -1, 0, 1, -1]


def test_padded_rows_stay_dropped_on_the_rank_of_the_last_expert():
    # -1 must not alias the last expert, which this rank owns.
    table = _local_expert_map(num_experts=4, num_local_experts=2, local_expert_offset=2)
    topk_ids = torch.tensor([[-1, 3], [2, 0], [-1, -1]], dtype=torch.int32)
    expected = torch.tensor([[-1, 1], [0, -1], [-1, -1]], dtype=torch.int32)
    assert torch.equal(table[topk_ids], expected)
