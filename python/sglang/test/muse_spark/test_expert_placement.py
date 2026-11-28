"""Muse Spark expert placement: local_expert_ids vs the shipped JSON digit strings."""

import json

from sglang.srt.layers.muse_spark import muse_spark_expert_placement as placement

TABLE = json.load(open(placement._DEFAULT_TABLE))
KEY = {k: v for k, v in TABLE.items() if k not in ("comment", "layers")}


def ids(layer, rank, **key):
    return placement.local_expert_ids(**{**KEY, **key}, layer_idx=layer, ep_rank=rank)


def test_layers_partition_experts():
    for layer, ranks in TABLE["layers"].items():
        per_rank = [ids(int(layer), r) for r in range(8)]
        assert all(len(x) == 32 and x == sorted(x) for x in per_rank)
        assert sorted(sum(per_rank, [])) == list(range(256))
    assert per_rank[5] == [e for e in range(256) if ranks[e] == "5"]


def test_default_fallback(monkeypatch):
    # None (contiguous default): unlisted layer, other key, switched off.
    assert ids(61, 0) is None
    assert ids(3, 0, model_type="x") is None
    monkeypatch.setenv("SGLANG_MUSE_SPARK_EXPERT_PLACEMENT", "0")
    assert ids(3, 0) is None
