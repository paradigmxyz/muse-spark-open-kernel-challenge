from __future__ import annotations
import logging
from collections import deque
from functools import cache
from typing import Optional, Sequence
import torch
from sglang.srt.environ import envs
from sglang.srt.utils import get_device_module
logger = logging.getLogger(__name__)
device_module = get_device_module()
WRITE_BACK_GATHER_BYTES = 64 << 20
WRITE_BACK_MIN_RUN_TOKENS = 16
WriteBackPlan = tuple[torch.Tensor, Optional[torch.Tensor], list[int], list[int]]
_uploads_in_flight: deque = deque()
@cache
def _upload_stream(device: torch.device):
    logger.info("HiCache write-back indices: uploaded on a side stream, %s", device)
    return device_module.Stream(device)
def plan_write_back_runs(host_indices: torch.Tensor) -> Optional[WriteBackPlan]:
    count = host_indices.numel()
    if count < WRITE_BACK_MIN_RUN_TOKENS or host_indices.is_cuda:
        return None
    order = None
    if bool((host_indices[1:] < host_indices[:-1]).any()):
        host_indices, order = torch.sort(host_indices)
    breaks = torch.nonzero(host_indices[1:] != host_indices[:-1] + 1).flatten() + 1
    if (breaks.numel() + 1) * WRITE_BACK_MIN_RUN_TOKENS > count:
        return None
    bounds = [0, *breaks.tolist(), count]
    starts = host_indices[bounds[:-1]].tolist()
    return host_indices, order, bounds, starts
def can_gather_rows(device_buffers: Sequence[torch.Tensor], device_ptrs: torch.Tensor, host_buffer: torch.Tensor,) -> bool:
    row_dim = host_buffer[0, 0].numel()
    if host_buffer.shape[1] != len(device_buffers):
        return False
    if not all(buf.is_contiguous() and buf.dtype == host_buffer.dtype and buf.numel() % row_dim == 0 for buf in device_buffers):
        return False
    return device_ptrs.tolist() == [buf.data_ptr() for buf in device_buffers]
def _on_device(index: torch.Tensor, device: torch.device) -> torch.Tensor:
    if index.device == device:
        return index
    if index.device.type != "cpu" or not envs.SGLANG_HICACHE_ASYNC_INDEX.get():
        return index.to(device)
    side = _upload_stream(device)
    while _uploads_in_flight and _uploads_in_flight[0][0].query():
        _uploads_in_flight.popleft()
    pinned = index.pin_memory()
    with device_module.stream(side):
        moved = pinned.to(device, non_blocking=True)
    done = device_module.Event()
    done.record(side)
    consumer = device_module.current_stream(device)
    consumer.wait_event(done)
    moved.record_stream(consumer)
    _uploads_in_flight.append((done, pinned))
    return moved
def prepare_write_back_indices(device_indices: torch.Tensor, plan: WriteBackPlan, device: torch.device) -> torch.Tensor:
    order = plan[1]
    device_indices = _on_device(device_indices, device)
    if order is None:
        return device_indices
    return device_indices.index_select(0, _on_device(order, device))
def write_back_runs(device_buffers: Sequence[torch.Tensor], host_buffer: torch.Tensor, device_indices: torch.Tensor, plan: WriteBackPlan,) -> None:
    _, _, bounds, starts = plan
    count = bounds[-1]
    layer_num = len(device_buffers)
    row_dim = host_buffer[0, 0].numel()
    device_rows = [buf.view(-1, row_dim) for buf in device_buffers]
    host_rows = host_buffer.view(host_buffer.shape[0], layer_num, row_dim)
    slice_bytes = layer_num * row_dim * host_buffer.element_size()
    slice_tokens = max(WRITE_BACK_GATHER_BYTES // slice_bytes, 1)
    run = 0
    for begin in range(0, count, slice_tokens):
        end = min(begin + slice_tokens, count)
        index = device_indices[begin:end]
        gathered = torch.stack([rows.index_select(0, index) for rows in device_rows], dim=1)
        token = begin
        while token < end:
            stop = min(bounds[run + 1], end)
            host_begin = starts[run] + token - bounds[run]
            host_rows[host_begin : host_begin + stop - token].copy_(gathered[token - begin : stop - begin], non_blocking=True)
            token = stop
            if stop == bounds[run + 1]:
                run += 1
