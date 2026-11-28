from __future__ import annotations

import torch

from sglang.srt.utils.common import ceil_div

O_PROJ_MIN_TOKENS = 16384


def copy_engine_supported(
    *, capability: tuple[int, int], world_size: int, symm_mem: bool, max_tokens: int
) -> bool:
    return (
        capability[0] == 9
        and world_size > 1
        and symm_mem
        and max_tokens >= O_PROJ_MIN_TOKENS
    )


def o_proj_supported(weights: list[torch.Tensor]) -> bool:
    return bool(weights) and all(
        w.dtype == torch.bfloat16 and w.shape == weights[0].shape and w.is_contiguous()
        for w in weights
    )


def memcpy2d_args(dst: torch.Tensor, src: torch.Tensor) -> tuple[int, ...]:
    itemsize = dst.element_size()
    return (
        dst.data_ptr(),
        dst.stride(0) * itemsize,
        src.data_ptr(),
        src.stride(0) * itemsize,
        dst.shape[1] * itemsize,
        dst.shape[0],
    )


def pull_pitched(dst: torch.Tensor, src: torch.Tensor) -> None:
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.cuda_utils import (
        checkCudaErrors,
        rt,
    )

    checkCudaErrors(
        rt.cudaMemcpy2DAsync(
            *memcpy2d_args(dst, src),
            rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
            torch.cuda.current_stream().cuda_stream,
        )
    )


class SPCopyEngine:
    def __init__(
        self,
        *,
        group_name: str,
        world_size: int,
        max_tokens: int,
        weights: list[torch.Tensor],
    ):
        from torch._C._distributed_c10d import _SymmetricMemory

        self.rows = ceil_div(max_tokens, world_size)
        self.world_size = world_size
        self.group_name = group_name
        self._o_n, self._o_k = weights[0].shape
        dtype = weights[0].dtype
        device = torch.device("cuda", torch.cuda.current_device())
        shape = (2, self.rows * world_size, self._o_k)
        self._o_region = _SymmetricMemory.empty_strided_p2p(
            shape, (shape[1] * shape[2], shape[2], 1), dtype, device, group_name
        )
        self._o_handle = _SymmetricMemory.rendezvous(self._o_region)
        self.rank = self._o_handle.rank
        self._o_inputs = [
            [
                self._o_handle.get_buffer(
                    peer, shape[1:], dtype, slot * shape[1] * shape[2]
                )
                for peer in range(world_size)
            ]
            for slot in range(2)
        ]
        self._o_full = torch.empty(
            (2, self._o_n, world_size * self._o_k), dtype=dtype, device=device
        )
        self._o_x = torch.empty(
            (self.rows, world_size * self._o_k), dtype=dtype, device=device
        )
        self.copy_stream = torch.cuda.Stream(device)
        self._o_weights = []
        self._o_exchange = 0
        self.o_proj_active = False

    def bind_o_proj_weights(self, weights: list[torch.Tensor]) -> None:
        from torch._C._distributed_c10d import _SymmetricMemory

        if not self._o_weights:
            for weight in weights:
                region = _SymmetricMemory.empty_strided_p2p(
                    tuple(weight.shape),
                    tuple(weight.stride()),
                    weight.dtype,
                    weight.device,
                    self.group_name,
                )
                region.copy_(weight)
                weight.data = region
                handle = _SymmetricMemory.rendezvous(region)
                self._o_weights.append(
                    (
                        handle,
                        [
                            handle.get_buffer(
                                peer, tuple(weight.shape), weight.dtype, 0
                            )
                            for peer in range(self.world_size)
                        ],
                    )
                )
        self._o_handle.barrier(channel=1)

    def o_proj_fits(self, tokens: int, width: int, dtype: torch.dtype) -> bool:
        return (
            bool(self._o_weights)
            and 0 < tokens <= self.rows * self.world_size
            and width == self._o_k
            and dtype == self._o_full.dtype
        )

    def _pull_o_weight(self, layer: int) -> None:
        full = self._o_full[layer % 2]
        for step in range(self.world_size):
            peer = (self.rank + step) % self.world_size
            pull_pitched(
                full[:, peer * self._o_k : (peer + 1) * self._o_k],
                self._o_weights[layer][1][peer],
            )

    def begin_forward(self, *, tokens: int, o_proj: bool) -> None:
        self.o_proj_active = (
            o_proj and O_PROJ_MIN_TOKENS <= tokens <= self.rows * self.world_size
        )
        self._o_exchange = 0
        if not self.o_proj_active:
            return
        self.copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.copy_stream):
            self._o_handle.barrier(channel=0)
        torch.cuda.current_stream().wait_stream(self.copy_stream)
        self.copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.copy_stream):
            self._pull_o_weight(0)

    def o_proj(self, x: torch.Tensor, *, layer: int) -> torch.Tensor:
        if not self.o_proj_active or not self.o_proj_fits(
            x.shape[0], x.shape[1], x.dtype
        ):
            raise ValueError("SP o_proj slots never grow; take the stock path")
        rows = ceil_div(x.shape[0], self.world_size)
        slot = self._o_exchange % 2
        self._o_exchange += 1
        local = self._o_inputs[slot][self.rank]
        local[: x.shape[0]].copy_(x)
        local[x.shape[0] : rows * self.world_size].zero_()
        self.copy_stream.wait_stream(torch.cuda.current_stream())
        out = self._o_x[:rows]
        with torch.cuda.stream(self.copy_stream):
            self._o_handle.barrier(channel=1)
            for step in range(self.world_size):
                peer = (self.rank + step) % self.world_size
                pull_pitched(
                    out[:, peer * self._o_k : (peer + 1) * self._o_k],
                    self._o_inputs[slot][peer][
                        self.rank * rows : (self.rank + 1) * rows
                    ],
                )
        torch.cuda.current_stream().wait_stream(self.copy_stream)
        if layer + 1 < len(self._o_weights):
            self.copy_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.copy_stream):
                self._pull_o_weight(layer + 1)
        return torch.nn.functional.linear(out, self._o_full[layer % 2])
