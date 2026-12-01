import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch

logger = logging.getLogger(__name__)
WIDTH = 8


class DFlashTreeGraphs:
    capture_labels = ("linear", "dflash_tree")

    @staticmethod
    def select(forward_batch):
        if (
            forward_batch.forward_mode.is_target_verify()
            and getattr(forward_batch.spec_info, "tree_ancestry", None) is not None
        ):
            return "dflash_tree"
        return "linear"


def create_tree_graphs(runner):
    model_runner = runner.model_runner
    if (
        not runner.capture_forward_mode.is_target_verify()
        or not model_runner.spec_algorithm.is_dflash_family()
        or model_runner.is_draft_worker
        or model_runner.device != "cuda"
    ):
        return None

    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.runtime_context import get_parallel

    backend = runner.attn_backend
    config = model_runner.model_config
    parallel = get_parallel()
    group = parallel.tp_group
    try:
        ok = (
            not runner.is_encoder_decoder
            and not runner.ragged_verify_mode
            and not runner.enable_two_batch_overlap
            and not runner.enable_pdmux
            and parallel.pp_size == 1
            and (
                parallel.tp_size == 1
                or getattr(parallel.tp_group.pynccl_comm, "available", 0)
            )
            and parallel.attn_cp_size == 1
            and parallel.attn_dcp_size == 1
            and not parallel.attn_dp_enabled
            and runner.captured_req_width == WIDTH
            and isinstance(backend, FlashAttentionBackend)
            and torch.cuda.get_device_capability(model_runner.gpu_id) == (9, 0)
            and model_runner.spec_algorithm.is_dflash()
            and config.hf_text_config.model_type == "muse_spark_text"
            and config.head_dim == config.v_head_dim == 64
            and config.swa_head_dim == config.swa_v_head_dim == 64
            and backend.fa_impl_ver == 3
            and backend.page_size == 1
            and backend.topk <= 1
            and backend.kv_cache_dtype == torch.float8_e4m3fn
            and backend.use_sliding_window_kv_pool
            and backend.sliding_window_size == model_runner.sliding_window_size
            and backend.sliding_window_size >= WIDTH - 1
            and backend._in_graph_full_to_swa_index_mapping() is not None
            and not backend.use_mla
            and not backend.fa_skip_kv_cache
            and backend.local_attn_builder is None
            and backend._kv_shard_pool is None
            and not backend.kv_index_translator.is_translating
        )
    except Exception:  # noqa: BLE001
        ok = False
    if all(group.all_gather_object(ok)):
        try:
            from sglang.kernels.ops.speculative.tree import _jit_tree_module

            module = kernels()
            module["build_tree_attention_pages"]
            module["dflash_plan_selector_tree"]
            ok = _jit_tree_module() is not None
        except Exception:  # noqa: BLE001
            ok = False
        if all(group.all_gather_object(ok)):
            return DFlashTreeGraphs()
    logger.warning("DFlash tree verify off: not every TP rank qualifies")
    return None


@cache
def kernels():
    from sglang.kernels.kda_kernels.muse_spark_sm90 import cu_runtime

    source = Path(__file__).with_suffix(".cu").read_text()
    return cu_runtime.build(source, tag="dflash_tree")


@dataclass
class DFlashTree:
    tokens: torch.Tensor
    positions: torch.Tensor
    child: torch.Tensor
    sibling: torch.Tensor
    ancestors: torch.Tensor

    @classmethod
    def _allocate(cls, block_ids):
        return cls(
            torch.empty_like(block_ids),
            torch.empty_like(block_ids),
            torch.empty_like(block_ids),
            torch.empty_like(block_ids),
            torch.empty_like(block_ids, dtype=torch.uint8),
        )

    @classmethod
    def from_selector(cls, block_ids, ids, scores, greedy, prefix_lengths):
        tree = cls._allocate(block_ids)
        kernels()["dflash_plan_selector_tree"].launch(
            (block_ids.shape[0],),
            (32,),
            block_ids,
            ids,
            scores,
            greedy,
            prefix_lengths.to(torch.int64),
            tree.tokens,
            tree.positions,
            tree.child,
            tree.sibling,
            tree.ancestors,
        )
        return tree

    def accept(self, batch, target, logits_output, token_to_kv_pool_allocator):
        from sglang.kernels.ops.speculative.spec_tree import verify_tree_greedy_func
        from sglang.srt.speculative.spec_utils import (
            move_accept_tokens_to_target_kvcache,
        )

        requests = self.tokens.shape[0]
        nodes = torch.arange(
            self.tokens.numel(), dtype=torch.int64, device=self.tokens.device
        )
        predict = torch.zeros_like(nodes, dtype=torch.int32)
        selected = torch.full_like(self.tokens, -1, dtype=torch.int32)
        drafts = torch.empty((requests,), dtype=torch.int32, device=self.tokens.device)
        predict, selected, drafts = verify_tree_greedy_func(
            predicts=predict,
            accept_index=selected,
            accept_token_num=drafts,
            candidates=self.tokens,
            retrieve_index=nodes.view_as(self.tokens),
            retrieve_next_token=self.child,
            retrieve_next_sibling=self.sibling,
            target_predict=target.view_as(self.tokens),
            topk=2,
        )
        committed = drafts + 1
        move_accept_tokens_to_target_kvcache(
            batch, selected, drafts, token_to_kv_pool_allocator
        )
        indices = selected.clamp_min(0).view(-1)
        out = predict.index_select(0, indices).view_as(self.tokens).to(torch.int64)
        if logits_output.hidden_states is not None:
            logits_output.hidden_states = logits_output.hidden_states.index_select(
                0, indices
            )
        bonus = out.gather(1, drafts.to(torch.int64)[:, None]).flatten()
        return drafts, committed, bonus, out


@dataclass
class AttentionPages:
    full_prefix_lens: torch.Tensor
    swa_prefix: torch.Tensor
    swa_prefix_lens: torch.Tensor
    full_suffix: torch.Tensor
    full_suffix_lens: torch.Tensor
    swa_suffix: torch.Tensor
    swa_suffix_lens: torch.Tensor

    @classmethod
    def allocate(cls, batch, window, device):
        def ints(*shape):
            return torch.empty(shape, dtype=torch.int32, device=device)

        return cls(
            ints(batch),
            ints(batch, window - WIDTH),
            ints(batch),
            ints(batch * WIDTH, WIDTH),
            ints(batch * WIDTH),
            ints(batch * WIDTH, WIDTH),
            ints(batch * WIDTH),
        )

    def prepare(self, full_prefix, prefix_lens, proposal_slots, ancestry, full_to_swa):
        width = self.swa_prefix.shape[1]
        kernels()["build_tree_attention_pages"].launch(
            (prefix_lens.numel(), max(1, (width + 127) // 128)),
            (128,),
            full_prefix,
            prefix_lens.to(torch.int32),
            proposal_slots,
            ancestry,
            full_to_swa,
            self.full_prefix_lens,
            self.swa_prefix,
            self.swa_prefix_lens,
            self.full_suffix,
            self.full_suffix_lens,
            self.swa_suffix,
            self.swa_suffix_lens,
            full_prefix.stride(0),
            width + WIDTH,
            ancestry.shape[0],
        )

    def for_batch(self, batch):
        rows = batch * WIDTH
        return AttentionPages(
            self.full_prefix_lens[:batch],
            self.swa_prefix[:batch],
            self.swa_prefix_lens[:batch],
            self.full_suffix[:rows],
            self.full_suffix_lens[:rows],
            self.swa_suffix[:rows],
            self.swa_suffix_lens[:rows],
        )
