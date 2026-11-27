"""Per-batch dynamic guests of the large-batch SP MoE."""

import ctypes
import logging
from typing import Sequence, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_EP_SIZE = 8
_EP_REPLICAS = 6
_SLOT_PEER = (1, 4, 2, 3, 5, 6, 7)


def maybe_prepare_dynamic_guests(layers: Sequence[torch.nn.Module]) -> None:
    from sglang.srt.distributed import get_tp_group

    layers = [m for m in layers if m.use_fused_w4a16]
    group = get_tp_group()
    if not layers or group.world_size != _EP_SIZE or layers[0].global_num_experts != _EP_SIZE * layers[0].num_local_experts: return
    if "expandable_segments:True" in torch._C._accelerator_getAllocatorSettings():
        logger.warning("MoE dynamic guests off: CUDA IPC cannot map expandable segments")
        return
    setup = _Setup(layers, group.cpu_group, group.rank_in_group)
    for m in layers: m.dynamic_guest_setup = setup


class _Setup:
    def __init__(self, layers: Sequence[torch.nn.Module], cpu_group, rank: int):
        self._layers, self._cpu_group, self._rank, self._pending = layers, cpu_group, rank, len(layers)

    def install_replicas(self, layer: torch.nn.Module) -> None:
        ts = (layer.w13_weight, layer.w2_weight, layer.w13_weight_scale_2, layer.w2_weight_scale_2)
        layer.ep_replica_plan = (
            ts[0].new_full((_EP_SIZE, _EP_REPLICAS), -1, dtype=torch.int32), self._rank,
            *(t.new_empty((_EP_REPLICAS,) + t.shape[1:]) for t in ts),
        )

    def on_repacked(self) -> None:
        self._pending -= 1
        if self._pending: return
        from sglang.kernels.ops.moe.muse_spark_nvfp4_w4a16_moe import DYNAMIC_GUESTS, DynamicGuests
        from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        torch.cuda.synchronize()
        lib = CudaRTLibrary()
        lib.cudaSetDevice(torch.cuda.current_device())
        table, opened = _peer_weight_table(self._layers, self._cpu_group, self._rank, lib)
        _fill_static_replicas(self._layers, table, self._rank, lib)
        w13, w2, g = self._layers[0].w13_weight, self._layers[0].w2_weight, DYNAMIC_GUESTS
        stage = (w13.new_empty((g,) + w13.shape[1:]), w2.new_empty((g,) + w2.shape[1:]),
                 w13.new_empty(2 * g, dtype=torch.float32))
        gsrc = w13.new_full((g,), -1, dtype=torch.int32)
        table = table.to(w13.device)
        for li, m in enumerate(self._layers): m.dynamic_guests = DynamicGuests(stage, gsrc, table[li])
        logger.info("MoE dynamic guests: %d layers, %d peer segments mapped", len(self._layers), opened)


def _ipc_handle(t: torch.Tensor, lib) -> Tuple[bytes, int]:
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    rc = ctypes.CDLL("libcuda.so.1").cuMemGetAddressRange_v2(ctypes.byref(base), ctypes.byref(size), ctypes.c_uint64(t.data_ptr()))
    if rc != 0: raise RuntimeError(f"cuMemGetAddressRange failed ({rc})")
    return bytes(lib.cudaIpcGetMemHandle(ctypes.c_void_p(base.value)).internal), t.data_ptr() - base.value


def _peer_weight_table(layers: Sequence[torch.nn.Module], cpu_group, rank: int, lib) -> Tuple[torch.Tensor, int]:
    """[layers, ranks, 4] int64 {w13, w2, gs13, gs2} addresses, peers' opened here."""
    from sglang.srt.distributed.device_communicators.cuda_wrapper import cudaIpcMemHandle_t

    tensors = [(m.w13_weight, m.w2_weight, m.w13_weight_scale_2, m.w2_weight_scale_2) for m in layers]
    everyone = [None] * _EP_SIZE
    dist.all_gather_object(everyone, [[_ipc_handle(t, lib) for t in ts] for ts in tensors], group=cpu_group)
    opened, table = {}, torch.zeros((len(layers), _EP_SIZE, 4), dtype=torch.int64)
    for p, rows in enumerate(everyone):
        for li, row in enumerate(rows):
            for k, (handle, offset) in enumerate(row):
                if p != rank and handle not in opened:
                    h = cudaIpcMemHandle_t()
                    ctypes.memmove(ctypes.addressof(h), handle, len(handle))
                    opened[handle] = lib.cudaIpcOpenMemHandle(h).value
                table[li, p, k] = tensors[li][k].data_ptr() if p == rank else opened[handle] + offset
    return table, len(opened)


def _fill_static_replicas(layers: Sequence[torch.nn.Module], table: torch.Tensor, rank: int, lib) -> None:
    for li, m in enumerate(layers):
        plan = m.ep_replica_plan
        # a fixed spread, not from load statistics; no two slots of a layer hold the same expert
        held = torch.tensor([[32 * ((g + _SLOT_PEER[j]) % 8) + (7 * li + 5 * g + 11 * (j == 1)) % 32 for j in range(_EP_REPLICAS)] for g in range(_EP_SIZE)], dtype=torch.int32)
        for j, e in enumerate(held[rank].tolist()):
            for t, src in zip(plan[2:6], table[li, e // 32].tolist()):
                n = t[j].nbytes
                lib.cudaMemcpy(ctypes.c_void_p(t[j].data_ptr()), ctypes.c_void_p(src + e % 32 * n), n)
        plan[0].copy_(held)
