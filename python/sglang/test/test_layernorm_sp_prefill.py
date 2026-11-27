"""CPU regression tests for thresholded LayerNorm SP and prefill graph buckets."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import layernorm_sp_hook
from sglang.srt.layers import layernorm_sp
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner import prefill_cuda_graph_runner as prefill


class TestLayernormSPPrefill(unittest.TestCase):
    def buckets(self, tokens, threshold, alignment=1, enabled=True):
        parallel = SimpleNamespace(
            enable_layernorm_sp=enabled, layernorm_sp_min_tokens=threshold
        )
        with (
            patch.object(prefill, "get_parallel", return_value=parallel),
            patch.object(
                prefill,
                "get_cuda_graph_max_batch_size",
                side_effect=lambda n: (n + alignment - 1) // alignment * alignment,
            ),
        ):
            return prefill.get_prefill_num_tokens_to_capture(tokens)

    def test_filter_after_alignment(self):
        self.assertEqual(self.buckets([4, 12, 20], 20, alignment=8), [8, 16])
        self.assertEqual(self.buckets([1017, 1021, 1024], 1021, alignment=8), [])
        self.assertEqual(self.buckets([4, 4, 8], 1), [])

    def test_unthresholded_and_disabled_unchanged(self):
        for threshold, enabled in ((0, True), (1, False)):
            self.assertEqual(
                self.buckets([4, 12, 20], threshold, alignment=8, enabled=enabled),
                [8, 16, 24],
            )

    def test_capture_replay_and_eager_decisions(self):
        buckets = self.buckets([256, 512, 768, 960, 1024, 16384], 1024)
        parallel = SimpleNamespace(layernorm_sp_min_tokens=1024)
        with (
            patch.object(layernorm_sp, "layernorm_sp_enabled", return_value=True),
            patch.object(layernorm_sp, "get_parallel", return_value=parallel),
        ):
            # Full's eager tail sees raw rows; BCG's tail sees padded rows.
            for raw in (200, 511, 750, 960):
                padded = prefill.PrefillCudaGraphRunner._pad_to_bucket(raw, buckets)
                self.assertFalse(layernorm_sp.runs_sp(ForwardMode.EXTEND, padded))
                self.assertFalse(layernorm_sp.runs_sp(ForwardMode.EXTEND, raw))
            # No fitting bucket: eager below T remains non-SP, including T-1.
            for raw in (961, 1023, 1024, 16384):
                self.assertGreater(raw, max(buckets))
                self.assertEqual(
                    layernorm_sp.runs_sp(ForwardMode.EXTEND, raw), raw >= 1024
                )
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                self.assertFalse(layernorm_sp.runs_sp(mode, 16384))

    def test_replay_rejects_threshold_and_missing_bucket(self):
        runner = object.__new__(prefill.PrefillCudaGraphRunner)
        runner.capture_num_tokens = self.buckets([512, 768, 960, 1024], 1024)
        runner.max_num_tokens = max(runner.capture_num_tokens)
        runner._qwen_bcg_hc_sidechannel = runner._qwen_bcg_mtp_draft = False
        runner._is_full_backend = False
        runner._captured_attn_metadata_max_bs = None
        runner.prefill_backend_name = Backend.BREAKABLE
        runner.has_mha_companion_layers = False
        runner._has_uncapturable_chunked_prefix = lambda prefix: False
        runner.max_context_size = runner.max_seq_len = None
        for tokens, eligible in (
            (200, False),
            (750, True),
            (960, True),
            (961, False),
            (1024, False),
            (16384, False),
        ):
            self.assertEqual(
                runner.can_replay_locally(
                    batch_size=1,
                    num_tokens=tokens,
                    input_embeds=None,
                    replace_embeds=None,
                    prefix_lens=[4096],
                    is_target_verify=False,
                    capture_hidden_mode=None,
                    return_logprob=False,
                ),
                eligible,
            )

    def test_logits_exit_agrees_with_entry(self):
        parallel = SimpleNamespace(layernorm_sp_min_tokens=1024)
        hidden = torch.empty((1, 2))
        with (
            patch.object(layernorm_sp, "layernorm_sp_enabled", return_value=True),
            patch.object(layernorm_sp, "get_parallel", return_value=parallel),
            patch.object(layernorm_sp, "get_forward"),
            patch.object(layernorm_sp, "sp_exit_gather", return_value=hidden) as gather,
        ):
            for count in (750, 768, 1023, 1024, 16384):
                gather.reset_mock()
                layernorm_sp.maybe_exit_gather(
                    hidden_states=hidden,
                    hidden_states_before_norm=hidden,
                    input_ids=torch.empty(count),
                    forward_mode=ForwardMode.EXTEND,
                )
                self.assertEqual(gather.call_count, 2 if count >= 1024 else 0)

    def test_marlin_hook_preserves_selected_backend_only_with_threshold(self):
        for backend in (Backend.BREAKABLE, Backend.FULL, Backend.DISABLED):
            for threshold in (0, 1024):
                with self.subTest(backend=backend, threshold=threshold):
                    graph_config = CudaGraphConfig(
                        prefill=PhaseConfig(backend=backend, bs=[512, 1024, 16384])
                    )
                    cfg = SimpleNamespace(
                        layernorm_sp_min_tokens=threshold,
                        enable_layernorm_sp=True,
                        tp_size=8,
                        ep_size=8,
                        quantization="modelopt_fp4",
                        moe_a2a_backend="none",
                        moe_runner_backend="marlin",
                        speculative_algorithm="DFLASH",
                        pp_size=1,
                        cuda_graph_config=graph_config,
                    )
                    model = SimpleNamespace(
                        hf_config=SimpleNamespace(
                            architectures=["MuseSparkForConditionalGeneration"]
                        )
                    )
                    with (
                        patch.object(
                            layernorm_sp_hook, "resolving_view", return_value=cfg
                        ),
                        patch.object(
                            layernorm_sp_hook, "model_config_of", return_value=model
                        ),
                        patch.object(
                            layernorm_sp_hook, "attn_dp_enabled_of", return_value=False
                        ),
                        patch.object(layernorm_sp_hook, "validate_layernorm_sp"),
                        patch(
                            "sglang.srt.arg_groups.overrides.declare_resolution"
                        ) as declare,
                    ):
                        layernorm_sp_hook.handle_layernorm_sp(cfg)
                    if threshold:
                        declare.assert_not_called()
                        self.assertEqual(cfg.cuda_graph_config.prefill.backend, backend)
                    else:
                        self.assertEqual(
                            declare.call_args.kwargs[
                                "cuda_graph_config"
                            ].prefill.backend,
                            Backend.DISABLED,
                        )

    def test_entry_scatter_owns_only_local_rows(self):
        for count in (0, 1, 7, 8, 9, 17):
            x = torch.arange(count * 3).reshape(count, 3)
            shards = []
            for rank in range(8):
                group = SimpleNamespace(world_size=8, rank_in_group=rank)
                with patch.object(
                    layernorm_sp,
                    "get_parallel",
                    return_value=SimpleNamespace(tp_group=group),
                ):
                    shard = layernorm_sp.sp_entry_scatter(x)
                self.assertEqual(
                    shard.untyped_storage().nbytes(),
                    shard.numel() * shard.element_size(),
                )
                if count:
                    self.assertNotEqual(shard.data_ptr(), x.data_ptr())
                shards.append(shard)
            gathered = torch.cat(shards)
            torch.testing.assert_close(gathered[:count], x)
            self.assertEqual(torch.count_nonzero(gathered[count:]).item(), 0)


if __name__ == "__main__":
    unittest.main()
