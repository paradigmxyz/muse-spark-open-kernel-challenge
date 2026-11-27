"""Decode-only CUDA graphs for DFlash's target-hidden to draft-KV commit."""

import logging
from collections.abc import Callable, Sequence

import torch

logger = logging.getLogger(__name__)


class DFlashKVMaterializeGraph:
    """Capture unpadded sizes after KV sizing on their first invocation.

    Inputs and scratch are graph-private. The caller retains append weights,
    workspace and pools, releasing its workspace on disable.
    Append must be idempotent: warmup, capture and initial replay all write the
    same live slots. CUDA capture executes the work while recording it.
    """

    def __init__(
        self,
        *,
        append: Callable[..., None],
        capture_bs: Sequence[int],
        block_size: int,
        on_disable: Callable[[], None] | None = None,
    ) -> None:
        self._append = append
        self._capture_bs = frozenset(capture_bs)
        self._max_bs = max(self._capture_bs)
        self._block_size = block_size
        self._inputs: dict[str, torch.Tensor] = {}
        self._sliced_inputs: dict[int, dict[str, torch.Tensor]] = {}
        self._on_disable = on_disable
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._warmed: set[int] = set()
        self._stream = None
        self._owner_stream = None
        self._pool = None
        self.disabled = False

    def _release(self) -> None:
        # Replay is asynchronous; retain graph inputs and the caller's workspace
        # until the last launch has finished, including a failed launch.
        if self._owner_stream is not None:
            self._owner_stream.synchronize()
        self._graphs.clear()
        self._sliced_inputs.clear()
        self._inputs.clear()
        self._warmed.clear()
        self._stream = None
        self._owner_stream = None
        self._pool = None

    def teardown(self) -> None:
        """Release graph-owned storage; do not flush the shared CUDA allocator."""
        self.disabled = True
        self._release()
        callback, self._on_disable = self._on_disable, None
        if callback is not None:
            callback()

    def _allocate_inputs(
        self, hidden_size: int, dtype: torch.dtype, device: torch.device
    ) -> None:
        max_rows = self._max_bs * self._block_size
        locations = torch.empty(
            (self._max_bs, self._block_size), dtype=torch.int64, device=device
        )
        self._inputs = {
            "target_hidden": torch.empty(
                (max_rows, hidden_size),
                dtype=dtype,
                device=device,
            ),
            "cache_loc": locations.view(-1),
            "cache_loc_2d": locations,
            "positions": torch.empty((max_rows,), dtype=torch.int64, device=device),
            "commit_lens": torch.empty(
                (self._max_bs,), dtype=torch.int32, device=device
            ),
        }
        with torch.cuda.device(device):
            self._stream = torch.cuda.Stream(device=device)
            self._pool = torch.cuda.graph_pool_handle()
        for bs in self._capture_bs:
            rows = bs * self._block_size
            self._sliced_inputs[bs] = {
                key: value[: bs if key in ("cache_loc_2d", "commit_lens") else rows]
                for key, value in self._inputs.items()
            }

    def _warm_and_capture(self, bs: int, current_stream) -> torch.cuda.CUDAGraph:
        inputs = self._sliced_inputs[bs]
        self._stream.wait_stream(current_stream)
        try:
            if bs not in self._warmed:
                with torch.cuda.stream(self._stream):
                    self._append(**inputs)
                self._warmed.add(bs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                pool=self._pool,
                stream=self._stream,
                capture_error_mode="thread_local",
            ):
                self._append(**inputs)
        finally:
            current_stream.wait_stream(self._stream)
        self._graphs[bs] = graph
        return graph

    @torch.inference_mode()
    def run(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        positions: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> bool:
        """Return False for eager fallback, True after this step's KV writes."""
        if self.disabled:
            return False
        try:
            return self._run(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                cache_loc_2d=cache_loc_2d,
                positions=positions,
                commit_lens=commit_lens,
            )
        except (RuntimeError, torch.OutOfMemoryError) as exc:
            logger.warning(
                "DFLASH draft-KV graph failed for batch size %d (%s: %s); "
                "releasing graph storage and using eager materialization.",
                commit_lens.numel(),
                type(exc).__name__,
                str(exc),
            )
            self.teardown()
            return False

    def _run(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        positions: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> bool:
        bs = commit_lens.numel()
        rows = bs * self._block_size
        if (
            self.disabled
            or bs not in self._capture_bs
            or target_hidden.ndim != 2
            or target_hidden.shape[0] != rows
            or cache_loc.shape != (rows,)
            or cache_loc_2d.shape != (bs, self._block_size)
            or positions.shape != (rows,)
            or commit_lens.shape != (bs,)
        ):
            return False

        device = target_hidden.device
        if any(
            tensor.device != device
            for tensor in (cache_loc, cache_loc_2d, positions, commit_lens)
        ):
            return False
        current_stream = torch.cuda.current_stream(device)
        # Captured inputs and the projection workspace are shared across sizes.
        # Keep this runner stream-affine rather than race concurrent replays.
        if target_hidden.is_cuda:
            with torch.cuda.device(device):
                if torch.cuda.is_current_stream_capturing():
                    return False
        if self._owner_stream is not None and current_stream != self._owner_stream:
            return False
        if self._inputs:
            hidden_buffer = self._inputs["target_hidden"]
            if (
                hidden_buffer.device != device
                or hidden_buffer.dtype != target_hidden.dtype
                or hidden_buffer.shape[1] != target_hidden.shape[1]
            ):
                logger.warning(
                    "DFLASH draft-KV graph inputs %s/%s do not match live %s/%s; "
                    "recapturing lazily.",
                    tuple(hidden_buffer.shape),
                    hidden_buffer.dtype,
                    tuple(target_hidden.shape),
                    target_hidden.dtype,
                )
                self._release()
        if not self._inputs:
            self._allocate_inputs(target_hidden.shape[1], target_hidden.dtype, device)
        self._owner_stream = current_stream
        inputs = self._sliced_inputs[bs]
        # Captured inputs retain fixed addresses, not the target's shared storage.
        inputs["target_hidden"].copy_(target_hidden)
        # Keep draft-pool locations, not compact request-table indices.
        inputs["cache_loc"].copy_(cache_loc)
        inputs["positions"].copy_(positions)
        inputs["commit_lens"].copy_(commit_lens)

        graph = self._graphs.get(bs)
        if graph is not None:
            graph.replay()
            return True

        self._warm_and_capture(bs, current_stream).replay()
        return True
