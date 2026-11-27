"""CUDA graphs for DFlash's post-verify draft KV append: project_target_hidden + fused KV store."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch

from sglang.srt.distributed.parallel_state import graph_capture

if TYPE_CHECKING:
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2


def _no_layer_write(*_) -> None:
    raise RuntimeError("A captured draft KV append needs direct pool storage")


class DraftKVAppendGraphs:
    """One graph per verify batch size up to ``max_bs``, replayed on the caller's stream.

    Every size is captured, so a replay runs exactly the eager path's shapes. The graphs read
    static input buffers and a copy of the worker's KV helper with its own workspace: an eager
    append (prefill) that grows the worker's workspace never frees storage a graph reads.

    ``verify_hidden``: the buffer every target verify graph leaves its packed hidden states in
    (``DecodeInputBuffers.aux_hidden_states``). When it fits, the graphs read it in place, and a
    replay handed exactly that storage skips the hidden copy.
    """

    @torch.inference_mode()
    def __init__(
        self,
        worker: DFlashWorkerV2,
        max_bs: int,
        verify_hidden: torch.Tensor | None = None,
    ):
        self._worker = worker
        self._source = worker._fused_kv_helper
        self._block = int(worker.block_size)
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        assert self._source._pool_table is not None
        assert self._source.max_position_hint is not None
        helper = copy.copy(self._source)
        helper._workspace_capacity = 0
        helper._workspace_dtype = None
        helper._proj_workspace = None
        helper._k_workspace = None
        helper._v_workspace = None
        self._helper = helper

        fc = worker.draft_model.fc
        rows = max_bs * self._block
        device = fc.weight.device
        self.reads_verify_hidden = (
            verify_hidden is not None
            and verify_hidden.ndim == 2
            and verify_hidden.shape[0] >= rows
            and verify_hidden.shape[1] == fc.in_features
            and verify_hidden.dtype == fc.weight.dtype
            and verify_hidden.device == device
            and verify_hidden.is_contiguous()
        )
        if self.reads_verify_hidden:
            self._hidden = verify_hidden[:rows]
        else:
            self._hidden = torch.zeros(
                (rows, int(fc.in_features)), dtype=fc.weight.dtype, device=device
            )
        self._loc = torch.zeros(rows, dtype=torch.int64, device=device)
        self._positions = torch.zeros_like(self._loc)
        # Zero commit lengths: the warm-up runs store nothing into the draft cache.
        self._commit_lens = torch.zeros(max_bs, dtype=torch.int32, device=device)
        helper._ensure_rope_cache(helper.max_position_hint)
        helper._ensure_workspace(rows, helper.flat_kv_weight_t.dtype)

        pool = torch.cuda.graph_pool_handle()
        with graph_capture() as capture:
            # Largest first, so the smaller graphs reuse its pool blocks.
            for bs in range(max_bs, 0, -1):
                for _ in range(3):  # lazily built kernels and allocator state
                    self._run(bs)
                capture.stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=capture.stream):
                    self._run(bs)
                self._graphs[bs] = graph
        torch.cuda.current_stream().wait_stream(capture.stream)

    def _run(self, bs: int) -> None:
        n = bs * self._block
        projected = self._worker.draft_model.project_target_hidden(self._hidden[:n])
        self._helper.materialize(
            ctx_hidden=projected,
            positions=self._positions[:n],
            write_layer_kv=_no_layer_write,
            cache_loc=self._loc[:n],
            commit_lens=self._commit_lens[:bs],
            commit_row_width=self._block,
        )

    @torch.inference_mode()
    def try_replay(
        self,
        hidden: torch.Tensor,
        loc: torch.Tensor,
        positions: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> bool:
        """Append ``bs`` verify windows of ``block`` rows through a graph; False: run eagerly.

        ``loc`` and ``positions`` are int64 ``[bs * block]``, ``commit_lens`` int32 ``[bs]``.
        """
        bs = int(commit_lens.shape[0]) if commit_lens.ndim == 1 else 0
        n = bs * self._block
        graph = self._graphs.get(bs)
        if (
            graph is None
            or self._worker._fused_kv_helper is not self._source
            or self._source._pool_table is not self._helper._pool_table
            or hidden.shape != (n, self._hidden.shape[1])
            or hidden.dtype != self._hidden.dtype
            or loc.shape != (n,)
            or positions.shape != (n,)
        ):
            return False
        offset = hidden.data_ptr() - self._hidden.data_ptr()
        if offset != 0 or not hidden.is_contiguous():
            if self.reads_verify_hidden and not (
                hidden.is_contiguous()
                and abs(offset) >= hidden.numel() * hidden.element_size()
            ):
                # Another view of the verify buffer: copy_ needs disjoint storage.
                return False
            self._hidden[:n].copy_(hidden)
        self._loc[:n].copy_(loc)
        self._positions[:n].copy_(positions)
        self._commit_lens[:bs].copy_(commit_lens)
        graph.replay()
        return True
