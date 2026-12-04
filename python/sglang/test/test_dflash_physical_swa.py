"""Local CPU lifecycle checks for the experimental window-only DFLASH pool.

No CI registration: competition patches can contain only python/sglang sources.
These checks do not execute FA4, CUDA graphs, VMM or real HiCache transfers.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.dflash_window_pool import (
    DFlashWindowKVPool,
    resolve_dflash_physical_swa,
)
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.kv_index_translator import KVIndexTranslator
from sglang.srt.mem_cache.kv_loc_plan import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.pool_configurator import (
    HybridSWAPoolConfigurator,
    MemoryPoolConfig,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker, HiCacheDraftMode

ROOT = Path(__file__).resolve().parents[3]


def worker_method(name):
    path = ROOT / "python/sglang/srt/speculative/dflash_worker_v2.py"
    module = ast.parse(path.read_text())
    cls = next(
        n
        for n in module.body
        if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2"
    )
    method = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    unit = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            method,
        ],
        type_ignores=[],
    )
    namespace = {}
    exec(compile(ast.fix_missing_locations(unit), str(path), "exec"), namespace)
    return namespace[name]


def make_pools(full=128, swa=48, layers=5, head_dim=16):
    target = SWAKVPool(
        size=full,
        size_swa=swa,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=head_dim,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[1],
        device="cpu",
    )
    allocator = SWATokenToKVPoolAllocator(
        full, swa, 1, torch.bfloat16, "cpu", target, False
    )
    # Full1 maps to SWA48: identity accidentally passing would conceal mistakes.
    allocator.swa_attn_allocator.free_pages = (
        allocator.swa_attn_allocator.free_pages.flip(0)
    )
    draft = DFlashWindowKVPool(
        size=full,
        size_swa=swa,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=head_dim,
        layer_ids=range(layers),
        device="cpu",
        post_capture_active=False,
        enable_memory_saver=False,
        host_allocator=allocator,
    )
    return target, allocator, draft


def test_actual_pool_storage_and_nonidentity_mapping():
    _, allocator, draft = make_pools()
    ids = allocator.alloc(8)
    physical = allocator.translate_loc_from_full_to_swa(ids)
    assert not torch.equal(ids, physical)
    assert (
        draft.full_to_swa_index_mapping.data_ptr()
        == allocator.full_to_swa_index_mapping.data_ptr()
    )
    assert draft.full_kv_pool.layer_num == 0
    assert draft.swa_kv_pool.layer_num == 5
    # Allocated sink row is included by the real pool, independently of full F.
    k_bytes, v_bytes = draft.get_kv_size_bytes()
    assert k_bytes + v_bytes == (48 + 1) * 5 * 1 * 16 * 2 * 2
    for lid in range(5):
        k = (
            torch.arange(128, dtype=torch.float32).reshape(8, 1, 16).to(torch.bfloat16)
            + lid
        )
        v = -k
        draft.set_kv_buffer(NS(layer_id=lid), KVWriteLoc(physical, physical=True), k, v)
        torch.testing.assert_close(
            draft.get_key_buffer(lid)[physical], k, rtol=0, atol=0
        )
        torch.testing.assert_close(
            draft.get_value_buffer(lid)[physical], v, rtol=0, atol=0
        )
    with pytest.raises(ValueError, match="physical SWA"):
        draft.set_kv_buffer(NS(layer_id=0), ids, k, v)
    # Normal FA4 calls carry both id spaces. Prefer swa_loc without remapping it.
    draft.set_kv_buffer(NS(layer_id=0), KVWriteLoc(ids, swa_loc=physical), k, v)
    torch.testing.assert_close(draft.get_key_buffer(0)[physical], k, rtol=0, atol=0)


def test_two_blocks_reserved_prefix_commit_and_reuse():
    _, allocator, draft = make_pools()
    prefix = allocator.alloc(16)
    future = allocator.alloc(2 * 8)
    prefix_swa = allocator.translate_loc_from_full_to_swa(prefix)
    future_swa = allocator.translate_loc_from_full_to_swa(future)
    assert len(torch.unique(torch.cat((prefix_swa, future_swa)))) == 32
    key = draft.get_key_buffer(3)
    key.fill_(-99)
    k = torch.arange(16 * 16).reshape(16, 1, 16).to(torch.bfloat16)
    v = -k
    draft.set_kv_buffer_prefix_valid(
        NS(layer_id=3),
        future_swa.view(2, 8),
        torch.tensor([3, 1], dtype=torch.int32),
        k,
        v,
    )
    live = torch.tensor([0, 1, 2, 8])
    dead = torch.tensor([3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15])
    torch.testing.assert_close(key[future_swa[live]], k[live], rtol=0, atol=0)
    assert torch.all(key[future_swa[dead]] == -99)
    assert torch.all(key[prefix_swa] == -99)
    mapping_ptr = allocator.full_to_swa_index_mapping.data_ptr()
    # Exhaust remaining SWA rows so the next allocation must recycle the rows
    # just released by the old committed prefix, rather than unused storage.
    spare = allocator.alloc(16)
    assert spare is not None and allocator.swa_available_size() == 0
    allocator.free_swa(prefix[:8])
    assert torch.all(draft.translate_loc_from_full_to_swa(prefix[:8]) == 0)
    allocator.free_full(prefix[:8])
    replacement = allocator.alloc(8)
    assert allocator.full_to_swa_index_mapping.data_ptr() == mapping_ptr
    replacement_swa = draft.translate_loc_from_full_to_swa(replacement)
    assert torch.equal(replacement_swa, prefix_swa[:8])
    fresh = torch.full((8, 1, 16), 42, dtype=torch.bfloat16)
    draft.set_kv_buffer(
        NS(layer_id=3), KVWriteLoc(replacement_swa, physical=True), fresh, -fresh
    )
    torch.testing.assert_close(key[replacement_swa], fresh, rtol=0, atol=0)
    torch.testing.assert_close(key[future_swa[live]], k[live], rtol=0, atol=0)


def test_actual_location_plan_and_worker_domain():
    target, allocator, draft = make_pools()
    ids = allocator.alloc(16)
    req_table = ids.view(1, 16)
    with get_parallel().override(attn_dcp_size=1):
        target_translator = KVIndexTranslator(
            req_to_token=req_table,
            token_to_kv_pool_allocator=allocator,
            token_to_kv_pool=target,
            page_size=1,
            device="cpu",
        )
        draft_translator = KVIndexTranslator(
            req_to_token=req_table,
            token_to_kv_pool_allocator=allocator,
            token_to_kv_pool=draft,
            page_size=1,
            device="cpu",
            is_draft_worker=True,
        )
    plan = target_translator.plan(
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([8]),
        seq_lens_cpu=torch.tensor([8]),
        write_virtual=ids[8:],
        read_extent=8,
    )
    expected = allocator.translate_loc_from_full_to_swa(ids[8:])
    assert torch.equal(
        plan.write_ids(draft_translator, kind=IdSpaceKind.SLIDING_WINDOW), expected
    )
    worker = NS(
        draft_model_runner=NS(
            kv_index_translator=draft_translator, token_to_kv_pool=draft
        ),
        model_runner=NS(shared_read_done_event="early-target-event"),
    )
    assert torch.equal(worker_method("_draft_write_ids")(worker, plan), expected)
    assert worker.model_runner.shared_read_done_event is None
    # The default full-domain behavior stays available for ordinary draft pools.
    worker.draft_model_runner.token_to_kv_pool = NS()
    worker.model_runner.shared_read_done_event = "ordinary-event"
    assert torch.equal(worker_method("_draft_write_ids")(worker, plan), ids[8:])
    assert worker.model_runner.shared_read_done_event == "ordinary-event"


def test_post_capture_config_routes_f_and_s_to_separate_backing():
    _, allocator, draft = make_pools()
    full_calls, swa_calls = [], []
    draft.full_kv_pool._finalize_backing_tokens = lambda n: full_calls.append(n)
    draft.swa_kv_pool._finalize_backing_tokens = lambda n: swa_calls.append(n)
    pointer = draft.full_to_swa_index_mapping.data_ptr()
    config = MemoryPoolConfig(
        max_total_num_tokens=96,
        full_max_total_num_tokens=96,
        swa_max_total_num_tokens=32,
        dflash_physical_swa=True,
    )
    draft.finalize_backing(config)
    allocator.resize(config)
    assert full_calls == [96] and swa_calls == [32]
    assert draft.size == 96 and draft.size_swa == 32
    assert draft.full_to_swa_index_mapping.data_ptr() == pointer
    assert allocator.size_full == 96 and allocator.size_swa == 32
    assert torch.all(draft.full_to_swa_index_mapping[:-1] == 0)


def make_target_kvc():
    draft = NS(
        attention_arch=AttentionArch.MHA,
        dtype=torch.bfloat16,
        head_dim=128,
        v_head_dim=128,
        hf_config=NS(layer_types=["sliding_attention"] * 5, sliding_window=2048),
    )
    return NS(
        is_draft_worker=False,
        model_config=NS(attention_arch=AttentionArch.MHA),
        layer_info=NS(
            start_layer=0,
            end_layer=62,
            full_attention_layer_ids=list(range(1, 62, 4)),
            swa_attention_layer_ids=[i for i in range(62) if i % 4 != 1],
        ),
        dflash_draft_cell_size_per_token=2560,
        spec_algorithm=NS(is_dflash=lambda: True),
        is_hybrid_swa=True,
        mambaish_config=None,
        kv_shard_rank=None,
        page_size=1,
        attn_dp_size=1,
        pp_size=1,
        sliding_window_size=2047,
        spec_aux_config=NS(draft_model_config=draft, dflash_draft_num_layers=5),
    )


def guard_context():
    from contextlib import ExitStack

    stack = ExitStack()
    stack.enter_context(
        patch(
            "sglang.srt.mem_cache.dflash_window_pool.get_spec",
            return_value=NS(
                speculative_draft_physical_swa_cache=True,
                speculative_draft_attention_backend="fa4",
            ),
        )
    )
    stack.enter_context(
        patch(
            "sglang.srt.mem_cache.dflash_window_pool.get_memory",
            return_value=NS(
                enable_unified_memory=False,
                hicache_storage_backend=None,
                enable_unified_cache_external_linker=False,
                enable_hierarchical_cache=True,
            ),
        )
    )
    stack.enter_context(
        patch(
            "sglang.srt.mem_cache.dflash_window_pool.get_parallel",
            return_value=NS(attn_cp_size=1, attn_dcp_size=1),
        )
    )
    stack.enter_context(
        patch(
            "sglang.srt.mem_cache.dflash_window_pool.get_disagg",
            return_value=NS(
                disaggregation_mode="null", disaggregation_decode_retraction_backup=None
            ),
        )
    )
    stack.enter_context(
        patch("sglang.srt.platforms.current_platform.is_cuda", return_value=True)
    )
    return stack


@pytest.mark.parametrize(
    "empty_layers", ["full_attention_layer_ids", "swa_attention_layer_ids"]
)
def test_physical_draft_swa_requires_both_target_pool_components(empty_layers):
    kvc = make_target_kvc()
    setattr(kvc.layer_info, empty_layers, [])
    with guard_context(), pytest.raises(ValueError, match="both full and sliding"):
        resolve_dflash_physical_swa(kvc)


def test_eligibility_resolves_only_native_window_draft():
    with guard_context():
        assert resolve_dflash_physical_swa(make_target_kvc())
    with patch(
        "sglang.srt.mem_cache.dflash_window_pool.get_spec",
        return_value=NS(speculative_draft_physical_swa_cache=False),
    ):
        assert not resolve_dflash_physical_swa(NS(is_draft_worker=False))


@pytest.mark.parametrize(
    "change",
    [
        "full_layer",
        "larger_window",
        "wrong_layer_count",
        "page",
        "target_full_only",
        "asymmetric",
        "draft_fp16",
        "draft_mla",
        "dp",
        "pp",
        "sharding",
    ],
)
def test_eligibility_rejects_unsupported_requests(change):
    kvc = make_target_kvc()
    draft = kvc.spec_aux_config.draft_model_config
    if change == "full_layer":
        draft.hf_config.layer_types[0] = "full_attention"
    elif change == "larger_window":
        draft.hf_config.sliding_window = 4096
    elif change == "wrong_layer_count":
        kvc.spec_aux_config.dflash_draft_num_layers = 4
    elif change == "page":
        kvc.page_size = 64
    elif change == "target_full_only":
        kvc.is_hybrid_swa = False
    elif change == "asymmetric":
        draft.v_head_dim = 64
    elif change == "draft_fp16":
        draft.dtype = torch.float16
    elif change == "draft_mla":
        draft.attention_arch = AttentionArch.MLA
    elif change == "dp":
        kvc.attn_dp_size = 2
    elif change == "pp":
        kvc.pp_size = 2
    elif change == "sharding":
        kvc.kv_shard_rank = 0
    with guard_context(), pytest.raises(ValueError, match="physical-swa-cache"):
        resolve_dflash_physical_swa(kvc)


def test_unresolved_draft_bytes_and_external_linker_rejected():
    kvc = make_target_kvc()
    kvc.dflash_draft_cell_size_per_token = None
    with guard_context(), pytest.raises(ValueError, match="byte geometry"):
        resolve_dflash_physical_swa(kvc)
    with (
        guard_context(),
        patch(
            "sglang.srt.mem_cache.dflash_window_pool.get_memory",
            return_value=NS(
                enable_unified_memory=False,
                hicache_storage_backend=None,
                enable_unified_cache_external_linker=True,
                enable_hierarchical_cache=True,
            ),
        ),
        pytest.raises(ValueError, match="external cache"),
    ):
        resolve_dflash_physical_swa(make_target_kvc())


def test_hicache_rejects_draft_depth_beyond_target_transfer_stages():
    kvc = make_target_kvc()
    kvc.layer_info.end_layer = 4
    with guard_context(), pytest.raises(ValueError, match="transfer stages"):
        resolve_dflash_physical_swa(kvc)


def test_target_mode_is_handed_to_draft_and_validated():
    target, allocator, _ = make_pools()
    kvc = NS(
        is_draft_worker=True,
        memory_pool_config=MemoryPoolConfig(
            max_total_num_tokens=128, dflash_physical_swa=True
        ),
        token_to_kv_pool_allocator=allocator,
        kv_cache_dtype=torch.bfloat16,
    )
    assert resolve_dflash_physical_swa(kvc)
    kvc.kv_cache_dtype = torch.float16
    with pytest.raises(ValueError, match="BF16"):
        resolve_dflash_physical_swa(kvc)


@pytest.mark.parametrize("ratio", [0.8, 0.25, 0.125])
def test_actual_budget_solver_prices_draft_per_swa_token(ratio):
    model = NS(
        attention_arch=AttentionArch.MHA,
        head_dim=64,
        v_head_dim=64,
        swa_head_dim=64,
        swa_v_head_dim=64,
        get_num_kv_heads=lambda t: 2,
        get_swa_num_kv_heads=lambda t: 2,
    )
    kvc = NS(
        kv_cache_dtype_str="fp8_e4m3",
        model_config=model,
        kv_cache_dtype=torch.float8_e4m3fn,
        layer_info=NS(
            full_attention_layer_ids=list(range(16)),
            swa_attention_layer_ids=list(range(46)),
        ),
        sliding_window_size=2047,
        page_size=1,
        spec_algorithm=NS(
            is_eagle=lambda: False,
            is_standalone=lambda: False,
            is_dflash_family=lambda: True,
        ),
        is_draft_worker=False,
        dflash_draft_cell_size_per_token=2560,
        dflash_physical_swa=True,
        fused_entry_bytes=lambda host: None,
    )
    with (
        patch(
            "sglang.srt.model_executor.pool_configurator.get_parallel",
            return_value=NS(attn_tp_size=8, attn_dcp_size=1),
        ),
        patch(
            "sglang.srt.model_executor.pool_configurator.get_schedule",
            return_value=NS(swa_full_tokens_ratio=ratio),
        ),
        patch(
            "sglang.srt.model_executor.pool_configurator.get_memory",
            return_value=NS(enable_unified_memory=False),
        ),
    ):
        solver = HybridSWAPoolConfigurator(kvc)
    expected_cell = 4096 + ratio * (11776 + 2560)
    assert solver._cell_size == expected_cell
    budget = int(1889042 * (4096 + 0.8 * 11776 + 2560))
    config = solver.calculate_pool_sizes(budget, 1)
    assert config.dflash_physical_swa
    assert config.max_total_num_tokens == int(budget // expected_cell)
    assert config.swa_max_total_num_tokens == int(config.max_total_num_tokens * ratio)
    assert (
        config.full_max_total_num_tokens * 4096
        + config.swa_max_total_num_tokens * (11776 + 2560)
        <= budget
    )


def test_hicache_wait_and_overlap_write_lifetime():
    waits = []
    fake_event = NS(wait=lambda stage: waits.append(stage))
    worker = NS(
        hicache_draft_plan=NS(mode=HiCacheDraftMode.SIDECAR),
        primary_draft_kv_pool=NS(dflash_physical_swa=True),
        target_worker=NS(
            hicache_layer_transfer_counter=NS(events=[fake_event], num_layers=62)
        ),
    )
    BaseSpecWorker._wait_for_fused_hicache_load(worker, NS(hicache_consumer_index=0))
    assert waits == [61]
    BaseSpecWorker._wait_for_fused_hicache_load(worker, NS(hicache_consumer_index=-1))
    assert waits == [61]


@pytest.mark.parametrize("prefix", [0, 1, 2047, 2048, 2055, 16384])
def test_window_mask_never_reads_evicted_prefix_and_keeps_future_placeholders(prefix):
    # A shared physical SWA allocator does not overwrite a ring: both reserved
    # future blocks have distinct rows while the committed window remains live.
    width, window_left = 8, 2047
    positions = torch.arange(prefix + 2 * width)
    live = positions >= max(0, prefix - 2048)
    for query in range(prefix, prefix + width):
        visible = (positions[: prefix + width] - query).abs() <= window_left
        assert torch.all(live[: prefix + width][visible])
        assert torch.all(visible[prefix : prefix + width])


def test_actual_factory_and_capacity_handoff():
    _, allocator, _ = make_pools()
    kvc = NS(
        is_draft_worker=True,
        dflash_physical_swa=True,
        pool_page_size=1,
        kv_cache_dtype=torch.bfloat16,
        draft_attn_tp_size=8,
        model_config=NS(get_num_kv_heads=lambda tp: 1, head_dim=16, v_head_dim=16),
        layer_info=NS(start_layer=0, end_layer=5),
        device="cpu",
        post_capture_kv_active=False,
        token_to_kv_pool_allocator=allocator,
    )
    sizes = NS(full_max_total_num_tokens=128, swa_max_total_num_tokens=48)
    with patch(
        "sglang.srt.mem_cache.kv_cache_configurator.get_exec",
        return_value=NS(features=NS(enable_memory_saver=False)),
    ):
        pool = KVCacheConfigurator._build_token_to_kv_pool(
            kvc,
            sizes=sizes,
            is_dsa_model=False,
            is_dsv4_model=False,
            req_to_token_pool=None,
        )
    assert isinstance(pool, DFlashWindowKVPool)
    assert pool.size == 128 and pool.size_swa == 48 and pool.layer_num == 5
    assert pool.full_to_swa_index_mapping is allocator.full_to_swa_index_mapping
    config = MemoryPoolConfig(
        max_total_num_tokens=128,
        full_max_total_num_tokens=128,
        swa_max_total_num_tokens=48,
        dflash_physical_swa=True,
    )
    kvc.is_hybrid_swa = False
    kvc.loc_space_scale = 1
    kvc.model_config.hf_config = NS(architectures=["DFlashDraftModel"])
    resolved = KVCacheConfigurator._derive_pool_sizes(kvc, config=config)
    assert resolved.max_total_num_tokens == 128
    assert (
        resolved.full_max_total_num_tokens == 128
        and resolved.swa_max_total_num_tokens == 48
    )


def test_existing_swa_sidecar_builder_uses_swa_indices_and_trailing_policy():
    from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName
    from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler

    _, _, draft = make_pools()
    target_host = NS(size=512, page_size=1, layout="layer_first")
    tree = NS(
        cache_controller=NS(
            mem_pool_host=NS(entry_map={PoolName.SWA: NS(host_pool=target_host)})
        )
    )
    recorded = []

    def host_builder(**kwargs):
        recorded.append(kwargs)
        return NS(layer_num=5)

    with (
        patch.object(assembler, "_build_mha_mla_host_pool", side_effect=host_builder),
        patch.object(assembler, "_get_allocator_type", return_value=None),
        patch.object(assembler, "build_pool_entry", side_effect=lambda **kw: NS(**kw)),
    ):
        specs, entries = assembler.build_hicache_draft_sidecars(
            draft_device_pools=(draft,), tree_cache=tree
        )
    assert len(specs) == len(entries) == 1
    assert specs[0].pool_name == PoolName.DRAFT_SWA
    assert specs[0].indices_from_pool == PoolName.SWA
    assert specs[0].hit_policy == PoolHitPolicy.TRAILING_PAGES
    assert recorded[0]["pool"] is draft.swa_kv_pool
    assert recorded[0]["host_to_device_ratio"] == 512 / 48
    assert entries[0].device_pool is draft.swa_kv_pool
    assert entries[0].layer_mapping == {i: i for i in range(5)}


def test_legacy_server_args_positional_prefix_is_preserved():
    import hashlib

    from sglang.srt.arg_groups.field_order import POSITIONAL_FIELD_ORDER
    from sglang.srt.server_args import ServerArgs

    # Freeze all built-in constructor slots predating the physical-SWA option.
    # The literal prefix contract is portable: no Git checkout is needed.
    legacy_count = 546
    legacy_order = POSITIONAL_FIELD_ORDER[:legacy_count]
    assert hashlib.sha256("\0".join(legacy_order).encode()).hexdigest() == (
        "761cfff73d70fabd0ef790dfa84f7fbee2065ec27f5f6be3591bf97421c37a21"
    )
    assert (
        POSITIONAL_FIELD_ORDER.index("speculative_draft_physical_swa_cache")
        >= legacy_count
    )
    assert ServerArgs.__struct_fields__[:legacy_count] == legacy_order
    # ServerArgs construction is intentionally unresolved and retains raw inputs;
    # unique markers prove binding of every legacy positional argument.
    markers = [object() for _ in range(legacy_count)]
    args = ServerArgs(*markers)
    assert all(
        getattr(args, name) is value for name, value in zip(legacy_order, markers)
    )
    assert args.speculative_draft_physical_swa_cache is False


def test_cli_declares_default_off_flag():
    import argparse

    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args(
        ["--model-path", "placeholder", "--speculative-draft-physical-swa-cache"]
    )
    assert args.speculative_draft_physical_swa_cache is True
    args = parser.parse_args(["--model-path", "placeholder"])
    assert args.speculative_draft_physical_swa_cache is False


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
