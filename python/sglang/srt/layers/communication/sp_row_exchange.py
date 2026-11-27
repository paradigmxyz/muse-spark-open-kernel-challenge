from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, load_jit
from sglang.kernels.ops.communication.ipc_row_exchange import (
    MAX_TOP_K, MAX_WORLD, ipc_all_to_all_rows, ipc_barrier, ipc_combine_rows, ipc_dispatch_rows)
from sglang.srt.layers.communication.peer_maps import close_peer_maps, map_peer_tensors


@cache_once
def _rs_gemm():
    return load_jit(
        "rs_gemm_sm90", cuda_files=["gemm/rs_gemm_sm90.cuh"], cuda_wrappers=[("run", "sglang::RsGemmSm90::run")],
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"], extra_dependencies=["cutlass"])


class RowExchangeUnavailable(RuntimeError):
    pass


class SPRowExchange:
    def __init__(
        self, *, group, max_rows: int, width: int, dtype: torch.dtype, device: torch.device, gather: bool = True,
        reduce: bool, opened: Optional[torch.Tensor] = None) -> None:
        world = group.world_size
        problem = None
        if world > MAX_WORLD:
            problem = f"the IPC exchange spans at most {MAX_WORLD} ranks"
        elif reduce and dtype != torch.bfloat16:
            problem = "reductions add BF16 rows only"
        elif width * dtype.itemsize % 16:
            problem = "rows must be 16-byte multiples"
        self._mapped = False
        self._gathered = torch.empty((world * max_rows, width), dtype=dtype, device=device) if gather else None
        self._slots = torch.empty((world, max_rows, width), dtype=dtype, device=device) if reduce else None
        self._gather_flags = torch.zeros(2 * world, dtype=torch.int32, device=device)
        self._reduce_flags = torch.zeros(world, dtype=torch.int32, device=device)
        self._gather_counters = torch.zeros(3, dtype=torch.int32, device=device)
        self._reduce_counters = torch.zeros(3, dtype=torch.int32, device=device)
        self._opened = opened
        self.times = None if opened is None else self._gather_flags[world:]
        self._ranks = torch.empty(max_rows, dtype=torch.int32, device=device)
        torch.cuda.synchronize(device)
        buffers = [b for b in (self._gathered, self._slots) if b is not None]
        tensors = [self._gather_flags, self._reduce_flags] + buffers
        peer, reason = map_peer_tensors(tensors, cpu_group=group.cpu_group, problem=problem)
        if peer is None:
            raise RowExchangeUnavailable(reason)
        self._mapped = True
        mapped = [torch.tensor([ptrs[i] for ptrs in peer], dtype=torch.int64) for i in range(len(tensors))]
        self._peer_gather_flags, self._peer_reduce_flags = mapped[:2]
        self._peer_gathered: Optional[torch.Tensor] = mapped[2] if gather else None
        self._peer_slots: Optional[torch.Tensor] = mapped[-1] if reduce else None
        self._world = world
        self._rank = group.rank_in_group
        self._max_rows = max_rows
        self._width = width
        self._dtype = dtype
        self._num_blocks = 2 * torch.cuda.get_device_properties(device).multi_processor_count

    def accepts(self, *, rows: int, width: int, dtype: torch.dtype, top_k: int = 0) -> bool:
        return dtype == self._dtype and width == self._width and rows <= self._max_rows and top_k <= MAX_TOP_K

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        return self.dispatch(x, ids=None, dest=None)

    def dispatch(self, x: torch.Tensor, *, ids: Optional[torch.Tensor], dest: Optional[torch.Tensor]) -> torch.Tensor:
        ipc_dispatch_rows(
            x.contiguous(), ids=ids, dest=dest, peer_out=self._peer_gathered, peer_flags=self._peer_gather_flags,
            counters=self._gather_counters, ranks_out=None if ids is None else self._ranks, rank=self._rank,
            rows_max=self._max_rows, num_blocks=self._num_blocks, opened=self._opened)
        return self._gathered[: self._world * x.shape[0]]

    def all_to_all(self, x: torch.Tensor, rows: int) -> torch.Tensor:
        ipc_all_to_all_rows(
            x, peer_out=self._peer_gathered, peer_flags=self._peer_gather_flags, counters=self._gather_counters,
            rank=self._rank, rows_max=self._max_rows, num_blocks=self._num_blocks, rows=rows)
        return self._gathered.view(self._max_rows, -1)[:rows]

    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        return self.combine(partial, ids=None, dest=None)

    def combine(
        self, partial: torch.Tensor, *, ids: Optional[torch.Tensor], dest: Optional[torch.Tensor], push: bool = True
    ) -> torch.Tensor:
        partial = partial.contiguous()
        out = partial.new_empty((partial.shape[0] // self._world, partial.shape[1]))
        ipc_combine_rows(
            partial, ids=ids, dest=dest, peer_slots=self._peer_slots, peer_flags=self._peer_reduce_flags,
            counters=self._reduce_counters, ranks=None if ids is None else self._ranks, out=out, rank=self._rank,
            rows_max=self._max_rows, num_blocks=self._num_blocks, push=push)
        return out

    def gemm_reduce_scatter(self, x: torch.Tensor, linear) -> Optional[torch.Tensor]:
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        w, rows = linear.weight, x.shape[0] // self._world
        if not (
            not torch.compiler.is_compiling() and isinstance(linear.quant_method, UnquantizedLinearMethod)
            and not is_batch_invariant_mode_enabled() and self._slots is not None and x.dim() == 2
            and x.shape[0] == rows * self._world and 56 <= rows <= self._max_rows and self._width % 128 == 0
            and w.shape == (self._width, x.shape[1]) and x.shape[1] % 64 == 0 and x.dtype == w.dtype == torch.bfloat16
            and x.is_contiguous() and w.is_contiguous() and x.data_ptr() % 16 == w.data_ptr() % 16 == 0
            and torch.version.hip is None and torch.cuda.get_device_capability(x.device)[0] == 9
        ):
            return None
        _rs_gemm().run(x, w, self._peer_slots, rows, self._max_rows, self._rank, self._num_blocks // 2)
        ipc_barrier(peer_flags=self._peer_reduce_flags, counters=self._reduce_counters, rank=self._rank)
        partial = self._slots.view(-1, self._width)[self._rank * (self._max_rows - rows):][: x.shape[0]]
        return self.combine(partial, ids=None, dest=None, push=False)

    def route_targets(self, *, batch_rows: int, top_k: int) -> Optional[tuple[torch.Tensor, int]]:
        rows = batch_rows // self._world
        if self._slots is None or rows > self._max_rows or rows * top_k > self._world * self._max_rows:
            return None
        return self._peer_slots, rows * top_k

    def finish_routes(
        self, scores: torch.Tensor, *, norm_weight: Optional[torch.Tensor], eps: float, weight_first: bool
    ) -> torch.Tensor:
        from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum

        rows = scores.shape[0] // self._world
        scores = scores[self._rank * rows : (self._rank + 1) * rows]
        top_k = scores.shape[1]
        ipc_barrier(peer_flags=self._peer_reduce_flags, counters=self._reduce_counters, rank=self._rank)
        routes = self._slots.view(-1, self._width)[: rows * top_k].view(rows, top_k, self._width)
        return fused_post_expert_norm_weighted_sum(
            routes, scores, norm_weight=norm_weight, eps=eps, weight_first=weight_first)

    def close(self) -> None:
        close_peer_maps(self)

    __del__ = close
