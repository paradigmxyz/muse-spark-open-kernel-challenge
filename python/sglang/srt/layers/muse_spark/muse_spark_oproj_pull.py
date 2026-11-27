"""SP prefill o_proj without the reduce-scatter.

Today each rank multiplies its 1/8 of the heads for all tokens and reduce-scatters [M, 8192] partial sums (7/8 of
M x 16 KB over NVLink). Here each rank instead pulls the attention output of ITS M/8 tokens for all heads (1/8 of the
bytes) and runs one local GEMM with the full o_proj weight. The weight is known ahead of time: the copy engines
(no SMs) assemble layer L+1's full weight from the 8 ranks' slices while layer L's MoE runs, into a double buffer.

The rank slices live in one symmetric buffer that replaces the parameters' storage (memory neutral). Attention is a
graph break, so each captured segment is [o_proj L, MoE L, qkv L+1]: prefetch L+1 forks at o_proj L and joins before
attention L+1; buffer (L+1) % 2 was last read by o_proj L-1, which precedes the fork in stream order.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs

_ESZ = 2


class _State:
    def __init__(self, *, linears: List[torch.nn.Module], max_rows: int, group_name: str, world: int, rank: int):
        from torch._C._distributed_c10d import _SymmetricMemory

        device = linears[0].weight.device
        n, k = linears[0].weight.shape
        self.n, self.k, self.world, self.rank, self.device = n, k, world, rank, device
        self.layers = len(linears)
        self.max_rows = max_rows
        with torch.inference_mode(False):
            wflat = _SymmetricMemory.empty_strided_p2p((self.layers * n * k,), [1], torch.bfloat16, device, group_name)
            xflat = _SymmetricMemory.empty_strided_p2p((2 * max_rows * k,), [1], torch.bfloat16, device, group_name)
        self.wh, self.xh = _SymmetricMemory.rendezvous(wflat), _SymmetricMemory.rendezvous(xflat)
        self.wsym = wflat.view(self.layers, n, k)
        self.xsym = xflat.view(2, max_rows, k)
        for i, linear in enumerate(linears):
            self.wsym[i].copy_(linear.weight.data)
            linear.weight.data = self.wsym[i]
            linear._oproj_pull_index = i
        self.wptr = self._ptrs(self.wh)
        self.xptr = self._ptrs(self.xh)
        self.wfull = torch.empty((2, n, n), dtype=torch.bfloat16, device=device)
        self.abuf = torch.empty((max_rows // world, n), dtype=torch.bfloat16, device=device)
        self.copy_stream = torch.cuda.Stream(device=device)
        self.active = False

    def _ptrs(self, handle) -> List[int]:
        bases = getattr(handle, "buffer_ptrs", None)
        if bases is None:
            bases = [handle.get_buffer(r, [1], torch.uint8).data_ptr() for r in range(self.world)]
        return [int(b) for b in bases]

    def prefetch(self, layer: int) -> None:
        """On the copy stream: full weight of `layer` = the 8 ranks' [n, k] slices side by side."""
        main = torch.cuda.current_stream()
        self.copy_stream.wait_stream(main)
        slot, nk = layer % 2, self.n * self.k
        with torch.cuda.stream(self.copy_stream):
            for r in range(self.world):
                _memcpy2d(self.wfull[slot], r * self.k * _ESZ, self.n * _ESZ, self.wptr[r] + layer * nk * _ESZ,
                          self.k * _ESZ, self.k * _ESZ, self.n, self.device.index)

    def matmul(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        rows = x.shape[0]
        shard, slot = rows // self.world, layer % 2
        self.xsym[slot, :rows].copy_(x)
        self.xh.barrier(channel=0)
        a = self.abuf[:shard]
        base = (slot * self.max_rows + self.rank * shard) * self.k * _ESZ
        for r in range(self.world):
            _memcpy2d(a, r * self.k * _ESZ, self.n * _ESZ, self.xptr[r] + base, self.k * _ESZ, self.k * _ESZ, shard,
                      self.device.index)
        out = F.linear(a, self.wfull[slot])
        if layer + 1 < self.layers:
            # Forked after this GEMM so the weight copies overlap the MoE, not the pull above.
            self.prefetch(layer + 1)
        return out


_state: Optional[_State] = None
_module = None


def _memcpy2d(dst, dst_offset, dpitch, src, spitch, width, height, device_id) -> None:
    global _module
    if _module is None:
        from sglang.kernels.jit.utils import load_jit

        _module = load_jit("muse_spark_memcpy2d", cuda_files=["muse_spark/memcpy2d.cuh"],
                           cuda_wrappers=[("run", "muse_memcpy2d_run")])
    _module.run(dst, dst_offset, dpitch, src, spitch, width, height, device_id)


def enabled() -> bool:
    return envs.SGLANG_MUSE_SPARK_OPROJ_PULL.get()


def setup(*, layers, max_rows: int) -> None:
    """Collective (every TP rank, after weight loading): move the o_proj slices into symmetric memory."""
    global _state
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    linears = [layer.self_attn.o_proj for layer in layers]
    w = linears[0].weight
    if _state is not None or tp.world_size <= 1 or w.dtype != torch.bfloat16 or max_rows % tp.world_size:
        return
    if any(lin.weight.shape != w.shape or lin.weight.dtype != w.dtype or lin.bias is not None for lin in linears):
        return
    _state = _State(linears=linears, max_rows=max_rows, group_name=tp.cpu_group.group_name, world=tp.world_size,
                    rank=tp.rank_in_group)


def begin(num_padded_rows: int) -> None:
    """Every forward (0 rows outside SP prefill): decide for the whole forward and prefetch layer 0."""
    if _state is None:
        return
    _state.active = envs.SGLANG_MUSE_SPARK_OPROJ_PULL_MIN_ROWS.get() <= num_padded_rows <= _state.max_rows
    if _state.active:
        _state.prefetch(0)


def join() -> None:
    """Before each attention (a graph break): the next layer's weight copies must finish inside this segment."""
    if _state is not None and _state.active:
        torch.cuda.current_stream().wait_stream(_state.copy_stream)


def try_matmul(linear, x: torch.Tensor) -> Optional[torch.Tensor]:
    """This rank's [rows / world, n] o_proj output shard, or None to use the reduce-scatter path."""
    index = getattr(linear, "_oproj_pull_index", None)
    if _state is None or not _state.active or index is None or x.shape[0] % _state.world:
        return None
    return _state.matmul(index, x)
