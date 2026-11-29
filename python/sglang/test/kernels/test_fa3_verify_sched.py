"""FA3's shared verify scheduler metadata: each capture session starts with an empty
list. Muse Spark's defaults table, which turns it on, is tested with the side stream's."""

import unittest

import torch

from sglang.srt.layers.attention import flashattention_backend as fa
from sglang.test.test_utils import CustomTestCase


class TestCaptureSession(CustomTestCase):
    def test_init_cuda_graph_state_empties_the_list(self):
        backend = object.__new__(fa.FlashAttentionBackend)
        for name, value in dict(
            device=torch.device("cpu"),
            page_size=1,
            topk=1,
            max_context_len=64,
            speculative_num_draft_tokens=8,
            speculative_step_id=0,
            skip_prefill=False,
            is_draft_runner=False,
            is_encoder_decoder=False,
            use_sliding_window_kv_pool=False,
            fa_impl_ver=3,
            use_mla=False,
            kv_cache_dtype_str="fp8_e4m3",
            kv_cache_dtype=torch.float8_e4m3fn,
            local_attn_builder=None,
            is_prefill_aware_swa=False,
            target_verify_metadata={},
            full_cg_prefill_metadata=None,
            _get_scheduler_metadata=None,
            _captured_verify_scheduler_metadata=[torch.zeros(1), torch.zeros(1)],
        ).items():
            setattr(backend, name, value)
        fa.FlashAttentionBackend.init_cuda_graph_state(backend, 4, 32)
        self.assertEqual(backend._captured_verify_scheduler_metadata, [])


if __name__ == "__main__":
    unittest.main()
