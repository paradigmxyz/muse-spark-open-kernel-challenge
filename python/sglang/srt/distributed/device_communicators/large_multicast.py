"""Provide multicast reductions and graph-safe peer mappings."""

import os
import weakref
from contextlib import contextmanager

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.cuda_vmm_utils import (
    VmmGraphInputManager,
    align_down,
    align_up,
    check_drv,
    compute_graph_capture_bases,
    exchange_shareable_handles,
    import_peer_handle,
    is_vmm_pointer,
    make_rw_access_desc,
)


@cache_once
def _module(world_size):
    args = make_cpp_args(torch.bfloat16, world_size, is_arch_support_pdl())
    return load_jit(
        "large_multicast",
        *args,
        cuda_files=["distributed/large_multicast.cuh"],
        cuda_wrappers=[("run", f"LargeMulticastKernel<{args}>::run")],
    )


class LargeMulticast:
    reduce_sums = True
    """Register existing graph allocations without allocating a staging pool."""

    def __init__(self, comm):
        from cuda.bindings import driver

        self.driver = driver
        self.comm = comm
        self.addresses = torch.zeros(
            (131072, comm.world_size + 1), dtype=torch.uint64, device=comm.device
        )
        self.pending = []
        self.count = 1
        self.prepared = {}
        self.cache = {}
        self.multicast_mappings = []
        self.retained = []
        self.output_tensor = None
        self.output_handle = None
        self.module = _module(comm.world_size)
        from .custom_all_reduce_v2 import _allocate_symmetric_memory

        counts = [None] * comm.world_size
        dist.all_gather_object(
            counts,
            torch.cuda.get_device_properties(comm.device).multi_processor_count,
            group=comm.group,
        )
        self.num_blocks = min(32, min(counts))
        self.semaphore_tensor, self.semaphore_handle = _allocate_symmetric_memory(
            self.num_blocks * 128, comm.device, comm.group
        )
        self.semaphore_tensor.zero_()
        self.semaphore_mc = int(self.semaphore_handle.multicast_ptr)
        torch.cuda.synchronize(comm.device)
        dist.barrier(group=comm.group)
        self.manager = VmmGraphInputManager(
            obj=self, group=comm.group, rank=comm.rank, world_size=comm.world_size
        )
        prop = driver.CUmulticastObjectProp()
        prop.numDevices = comm.world_size
        prop.size = 512 * 1024 * 1024
        prop.handleTypes = (
            driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        prop.flags = 0
        self.granularity = int(
            check_drv(
                driver.cuMulticastGetGranularity(
                    prop,
                    driver.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_MINIMUM,
                ),
                "cuMulticastGetGranularity",
            )
        )

    def reserve_output_capacity(self, nbytes):
        from .custom_all_reduce_v2 import _allocate_symmetric_memory

        if self.output_tensor is not None and self.output_tensor.nbytes >= nbytes:
            return
        if self.output_tensor is not None:
            return
        self.output_tensor, self.output_handle = _allocate_symmetric_memory(
            nbytes, self.comm.device, self.comm.group
        )
        peers = [
            self.output_handle.get_buffer(i, [nbytes], torch.uint8).data_ptr()
            for i in range(self.comm.world_size)
        ]
        row = torch.tensor(
            [int(self.output_handle.multicast_ptr), *peers],
            dtype=torch.uint64,
            device=self.comm.device,
        )
        self.addresses[0].copy_(row)
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.group)

    def output(self, rows, hidden, dtype):
        nbytes = rows * hidden * 2
        if (
            dtype != torch.bfloat16
            or self.output_tensor is None
            or nbytes <= self.comm.max_size
            or nbytes > self.output_tensor.nbytes
        ):
            return None
        from sglang.srt.runtime_context import get_forward

        if getattr(get_forward(), "sp_active", False):
            return None
        return self.output_tensor[:nbytes].view(dtype).view(rows, hidden)

    def eligible(self, tensor):
        if (
            tensor.dtype != torch.bfloat16
            or tensor.nbytes <= self.comm.max_size
            or tensor.nbytes % 16
            or tensor.data_ptr() % 16
            or tensor.nbytes // 16 > 0xFFFFFFFF
            or not tensor.is_contiguous()
        ):
            return False
        if self._is_output(tensor):
            return False
        if not self.comm._graph_mode_allowed:
            return False
        if self.comm._can_use_graph():
            plan = self.prepared.get(id(tensor))
            return plan is not None and plan[0]() is tensor and plan[1]
        valid = is_vmm_pointer(tensor.data_ptr())
        capabilities = [None] * self.comm.world_size
        # A no from any rank disables this fast path on every rank.
        # Capture warm-up: the ranks check a pre-existing graph input together; the weak reference guards id() reuse.
        dist.all_gather_object(capabilities, valid, group=self.comm.group)
        self.prepared[id(tensor)] = weakref.ref(tensor), all(capabilities)
        return False

    @contextmanager
    def capture(self):
        yield
        if not self.pending:
            return
        chunks = {}
        local = []
        for pointer, nbytes in self.pending:
            bases, _, _ = compute_graph_capture_bases([(pointer, nbytes)])
            identity = []
            for base, size in bases:
                if base not in chunks:
                    handle = check_drv(
                        self.driver.cuMemRetainAllocationHandle(base),
                        "cuMemRetainAllocationHandle",
                    )
                    chunks[base] = handle
                    self.retained.append(handle)
                identity.append((int(base), int(size), int(chunks[base])))
            local.append((pointer, nbytes, identity))
        layouts = [None] * self.comm.world_size
        dist.all_gather_object(layouts, local, group=self.comm.group)
        self.mc_values = []
        for i, (pointer, nbytes) in enumerate(self.pending):
            key = tuple((rank[i][0], rank[i][1], tuple(rank[i][2])) for rank in layouts)
            if key not in self.cache:
                offsets = [rank[i][0] % self.granularity for rank in layouts]
                self.cache[key] = (
                    self._bind(pointer, nbytes) if len(set(offsets)) == 1 else 0
                )
            self.mc_values.append(self.cache[key])
        self.manager.register_graph_inputs()

    def get_graph_capture_bases(self):
        return compute_graph_capture_bases(self.pending)

    def register_peer_mapped_inputs(self, peers):
        values = [[mc, *row] for mc, row in zip(self.mc_values, peers)]
        rows = torch.tensor(values, dtype=torch.uint64, device=self.comm.device)
        self.addresses[self.count : self.count + len(values)].copy_(rows)
        torch.cuda.synchronize(self.comm.device)
        self.count += len(values)
        self.pending.clear()

    def _bind(self, pointer, nbytes):
        d = self.driver
        comm = self.comm
        start = align_down(pointer, self.granularity)
        size = align_up(pointer - start + nbytes, self.granularity)
        if comm.rank == 0:
            prop = d.CUmulticastObjectProp()
            prop.numDevices, prop.size, prop.flags = comm.world_size, size, 0
            prop.handleTypes = (
                d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            )
            handle = check_drv(d.cuMulticastCreate(prop), "cuMulticastCreate")
            owned = [handle]
        else:
            owned = []
        use_fabric, handles = exchange_shareable_handles(
            owned, comm.group, comm.rank, comm.world_size
        )
        try:
            if comm.rank != 0:
                assert not use_fabric
                handle = import_peer_handle(
                    None, handles[0, 0], use_fabric=False, peer_rank=0
                )
        finally:
            if not use_fabric:
                for fd in handles.values():
                    os.close(fd)
        check_drv(
            d.cuMulticastAddDevice(handle, comm.device.index), "cuMulticastAddDevice"
        )
        dist.barrier(group=comm.group)
        cursor = start
        while cursor < start + size:
            error, base, extent = d.cuMemGetAddressRange(cursor)
            check_drv((error,), "cuMemGetAddressRange")
            length = min(int(base) + int(extent) - cursor, start + size - cursor)
            check_drv(
                d.cuMulticastBindAddr(handle, cursor - start, cursor, length, 0),
                "cuMulticastBindAddr",
            )
            cursor += length
        dist.barrier(group=comm.group)
        address = int(
            check_drv(
                d.cuMemAddressReserve(size, self.granularity, 0, 0),
                "cuMemAddressReserve",
            )
        )
        check_drv(d.cuMemMap(address, size, 0, handle, 0), "cuMemMap(multicast)")
        check_drv(
            d.cuMemSetAccess(
                address, size, [make_rw_access_desc(comm.device.index)], 1
            ),
            "cuMemSetAccess",
        )
        self.multicast_mappings.append((handle, address, size))
        return address + pointer - start

    def _is_output(self, tensor):
        return (
            self.output_tensor is not None
            and tensor.data_ptr() == self.output_tensor.data_ptr()
            and tensor.nbytes <= self.output_tensor.nbytes
        )

    def reduce(self, tensor):
        if self._is_output(tensor):
            self.module.run(
                self.comm.obj,
                tensor,
                self.addresses[0],
                self.semaphore_tensor,
                self.semaphore_mc,
                self.num_blocks,
            )
            return tensor
        index = self.count + len(self.pending)
        if index >= self.addresses.shape[0]:
            raise RuntimeError("Multicast graph pointer table exhausted")
        self.pending.append((tensor.data_ptr(), tensor.nbytes))
        self.module.run(
            self.comm.obj,
            tensor,
            self.addresses[index],
            self.semaphore_tensor,
            self.semaphore_mc,
            self.num_blocks,
        )
        return tensor

    def close(self):
        self.manager.close()
        d = self.driver
        for handle, address, size in self.multicast_mappings:
            check_drv(d.cuMemUnmap(address, size), "cuMemUnmap(multicast)")
            check_drv(d.cuMemAddressFree(address, size), "cuMemAddressFree(multicast)")
            check_drv(
                d.cuMulticastUnbind(handle, self.comm.device.index, 0, size),
                "cuMulticastUnbind",
            )
            check_drv(d.cuMemRelease(handle), "cuMemRelease(multicast)")
        self.multicast_mappings.clear()
        for handle in self.retained:
            check_drv(d.cuMemRelease(handle), "cuMemRelease(input)")
        self.retained.clear()


from sglang.srt.utils.custom_op import register_custom_op


@register_custom_op(mutates_args=["tensor"])
def large_all_reduce_inplace(tensor: torch.Tensor, group_name: str) -> None:
    from sglang.srt.distributed.parallel_state import _groups

    group = _groups[group_name]()
    if group is None:
        raise RuntimeError("All-reduce group was destroyed")
    comm = group.ca_comm
    large = getattr(comm, "_large_multicast", None)
    if (
        large is not None
        and tensor.dtype == torch.bfloat16
        and tensor.nbytes > comm.max_size
        and tensor.nbytes % 16 == 0
        and tensor.is_contiguous()
        and large._is_output(tensor)
    ):
        large.reduce(tensor)
        return
    result = group.all_reduce(tensor)
    if result is not tensor:
        tensor.copy_(result)


class StockSumWorkspace(LargeMulticast):
    reduce_sums = False

    def output(self, rows, hidden, dtype):
        return None

    def eligible(self, tensor):
        return False
