# SPDX-License-Identifier: Apache-2.0
"""Expert swaps between the EP ranks of an SP prefill pass (muse_spark/expert_swap.cuh): the plan,
then the slots through every rank's symmetric buffer ([8][blocks] uint32 flags, a region a swap) and
the ids. Launches are static and allocate nothing; the work follows the plan in device memory."""

from typing import TYPE_CHECKING

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_SWAPS = 8
PLAN_INTS = 64 + 256


@cache_once
def jit_module() -> "Module":
    return load_jit(
        "muse_spark_expert_swap",
        cuda_files=["muse_spark/expert_swap.cuh"],
        cuda_wrappers=[
            ("plan", "sglang::muse_swap_plan"),
            ("exchange", "sglang::muse_swap_exchange"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def flag_bytes(blocks: int) -> int:
    return -(-MAX_SWAPS * blocks * 4 // 256) * 256


def plan_swaps(ids, *, counts, done, l2p, p2l, plan, max_swaps: int, cost: int) -> None:
    blocks = max(1, min(128, ids.numel() // 2048))
    jit_module().plan(ids, counts, done, l2p, p2l, plan, max_swaps, cost, blocks)


def _exchange(ids, plan, buffers, segments, region_bytes, regions, rank, blocks, push) -> None:
    flags = flag_bytes(blocks)
    jit_module().exchange(
        plan, buffers, segments, ids, flags, region_bytes, regions, rank, blocks, push
    )


def push_slots(ids, *, plan, buffers, segments, region_bytes, regions, rank, blocks) -> None:
    _exchange(ids, plan, buffers, segments, region_bytes, regions, rank, blocks, 1)


def pull_slots(ids, *, plan, buffers, segments, region_bytes, regions, rank, blocks) -> None:
    _exchange(ids, plan, buffers, segments, region_bytes, regions, rank, blocks, 0)
