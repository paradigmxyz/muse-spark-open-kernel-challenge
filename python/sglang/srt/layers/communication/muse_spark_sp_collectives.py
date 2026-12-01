import logging
import weakref

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_schedule

logger = logging.getLogger(__name__)


class MulticastRowGather:
    def __init__(self, comm, widths):
        from sglang.kernels.ops.communication.sp_collective import _jit_module

        self.comm = comm
        self.widths = widths
        self.workspace = weakref.ref(comm._pull_workspace)
        self.multicast_base = comm._pull_multicast_base
        self.launch = _jit_module(comm.world_size).all_gather_direct
        self.blocks = comm.config.num_mc_blocks

    def output(self, rows, width):
        nbytes = rows * width * torch.bfloat16.itemsize
        if width not in self.widths or rows <= 0 or rows % self.comm.world_size:
            return None
        workspace = self.workspace()
        return (
            None
            if workspace is None or nbytes > workspace.numel()
            else workspace[:nbytes].view(torch.bfloat16).view(rows, width)
        )

    def gather(self, shard, output):
        self.launch(
            self.comm.obj,
            shard.view(-1),
            output.view(-1),
            self.multicast_base,
            self.blocks,
            512,
        )

    def gather_rows(self, shard):
        if (
            shard.ndim != 2
            or shard.dtype != torch.bfloat16
            or shard.device != self.comm.device
            or not shard.is_contiguous()
        ):
            return None
        output = self.output(shard.shape[0] * self.comm.world_size, shard.shape[1])
        if output is not None:
            if shard.data_ptr() % 16 or self.comm.owns_pull_tensor(shard):
                shard = shard.clone()
            self.gather(shard, output)
        return output

    def check_plan(self):
        if not self.blocks:
            raise ValueError("the multicast plane has no launch blocks")
        device = self.comm.device
        world = self.comm.world_size
        capacity = self.workspace().numel() // (2 * world)
        shard = torch.empty(capacity, dtype=torch.int16, device=device)
        expected = torch.empty_like(shard)
        cases = []
        for width in self.widths:
            generator = torch.Generator(device=device).manual_seed(4283 + width)
            bank = torch.randint(
                -32768,
                32768,
                (world, 127, width),
                dtype=torch.int32,
                device=device,
                generator=generator,
            ).to(torch.int16)
            largest = capacity // width * world
            for rows in sorted({world, largest // (2 * world) * world, largest}):
                output = self.output(rows, width)
                if output is None:
                    raise ValueError(
                        f"unsupported gather verification shape {rows}x{width}"
                    )
                size = rows // world
                positions = (
                    torch.arange(rows, device=device).view(world, size) % bank.shape[1]
                )
                length = size * width
                cases.append(
                    (
                        output,
                        shard[:length].view(size, width),
                        expected[:length].view(size, width),
                        bank,
                        positions,
                    )
                )
        return cases

    def check(self, cases):
        rank = self.comm.rank
        same = True
        for output, shard, expected, bank, positions in cases:
            torch.index_select(bank[rank], 0, positions[rank], out=shard)
            self.gather(shard.view(torch.bfloat16), output)
            for peer, received in enumerate(
                output.view(torch.int16).split(shard.shape[0])
            ):
                torch.index_select(bank[peer], 0, positions[peer], out=expected)
                same &= torch.equal(received, expected)
        return same


def prepare(group, widths):
    if getattr(group, "_sp_gather_checked", False):
        return
    group._sp_gather_checked = True
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2

    def agreed(recipe):
        votes = group.all_gather_object(recipe)
        return recipe is not None and all(peer == recipe for peer in votes)

    comm = group.ca_comm
    reservation = None
    if (
        isinstance(comm, custom_all_reduce_v2.CustomAllReduceV2)
        and not comm.disabled
        and comm.pull_enabled
        and comm.has_multicast
        and comm.override_algo is None
        and comm.world_size == 8
        and torch.cuda.get_device_capability(comm.device) == (9, 0)
        and group.pymscclpp_comm is None
        and group._fi_workspace_hint is None
        and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        and widths
        and all(width > 0 and width % 8 == 0 for width in widths)
    ):
        chunk = get_schedule().chunked_prefill_size or 0
        world = comm.world_size
        max_pull_rows = 16384
        gather_rows = min(-(-chunk // world) * world, 2 * max_pull_rows)
        row_bytes = widths[0] * torch.bfloat16.itemsize
        reservation = (
            tuple(widths),
            max_pull_rows * row_bytes,
            gather_rows * row_bytes,
            comm.max_pull_size,
            comm._min_gather_bytes,
            custom_all_reduce_v2._FORCE_PULL_SIZE_KB,
        )
    if not agreed(reservation):
        return
    _, pull_bytes, gather_bytes, *_ = reservation
    comm.reserve_pull_capacity(pull_bytes, gather_nbytes=gather_bytes)
    plan = None
    try:
        if (
            comm._pull_workspace is not None
            and comm._pull_multicast_base
            and comm._pull_multicast_base % 16 == 0
            and comm._pull_base % 16 == 0
        ):
            gather = MulticastRowGather(comm, tuple(dict.fromkeys(widths)))
            plan = gather.check_plan()
    except Exception:
        logger.warning("SP multicast gather unavailable on rank %d", comm.rank)
    signature = (
        None
        if plan is None
        else (gather.blocks, tuple(tuple(output.shape) for output, *_ in plan))
    )
    if agreed(signature) and agreed(True if gather.check(plan) else None):
        group._sp_gather = gather
    if comm.rank == 0:
        logger.info(
            "SP multicast gather: %s", "on" if hasattr(group, "_sp_gather") else "off"
        )


def available(group):
    gather = getattr(group, "_sp_gather", None)
    if (
        gather is not None
        and not torch.compiler.is_compiling()
        and group.ca_comm is gather.comm
        and not gather.comm.disabled
        and gather.comm._pull_workspace is not None
        and gather.comm._pull_workspace is gather.workspace()
    ):
        return gather
    return None
