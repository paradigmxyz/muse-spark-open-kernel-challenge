# SPDX-License-Identifier: Apache-2.0
# 2026 Tyler Corbett
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Row partitions of replicated projections, with rank-ordered gathers."""

import torch


# Fewest total rows (the replicated M, before the split) at which the MoE
# unpooler is split by rows. Each rank still reads the whole weight, so a row
# block only saves time once the full GEMM is limited by tensor-core math
# rather than by reading the weight; below that, gathering the M x N BF16
# output is pure cost. Measured on the target node with 8 ranks inside CUDA
# graphs, as the full GEMM's time minus the row block's GEMM and all-gather,
# per call: -3 us at 1024 total rows, +27 us at 2048 and +572 us at 16384,
# with outputs bitwise equal to the full GEMM at every size. The floor is the
# smallest measured size that saves time. It counts total rows, so it was
# set for that 8-rank split. M is the same on every rank and fixed for each
# captured graph, so every rank takes the same branch.
UNPOOLER_MIN_TOTAL_ROWS = 2048

# Fewest total rows at which the MoE pooler and its pre-expert norm are split
# by rows. The pooler's row block does the unpooler's multiply-adds per row and
# gathers half the bytes per row (M x 4096): measured on the same 8 ranks in
# graphs, 70 us at 2048 total rows against 122 us for the unpooler's M x 8192
# gather. Row blocks of the pooler GEMM differed from the full GEMM at many
# sizes up to 768 total rows and matched it at every tested size from 1025
# up, so the floor also stays clear of that boundary.
POOLER_MIN_TOTAL_ROWS = UNPOOLER_MIN_TOTAL_ROWS


def supported(group, x, weight, *, replicated: bool) -> bool:
    """Check only host metadata; every rank must have the same input layout."""
    if not replicated or group is None or group.world_size < 2:
        return False
    if x.dim() != 2 or weight.dim() != 2 or x.shape[0] == 0:
        return False
    if not x.is_cuda or torch.cuda.get_device_capability(x.device)[0] != 9:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype:
        return False
    if x.device != weight.device or x.shape[1] != weight.shape[1]:
        return False
    if weight.shape[0] == 0 or not x.is_contiguous() or not weight.is_contiguous():
        return False
    if group.pymscclpp_comm is not None:
        return False
    comm = group.pynccl_comm
    if comm is None or not comm.available:
        return False
    if torch.cuda.is_current_stream_capturing() and comm.disabled:
        return False
    from sglang.srt.layers.quantization.unquant import get_bf16_gemm_backend

    # Shape-dependent GEMV or split-K dispatch can change the reduction order
    # when a full batch becomes a short shard. Qualify the cuBLAS path first.
    return get_bf16_gemm_backend().value in ("auto", "torch")


def owned_rows(x, world: int, rank: int):
    """Return an equal-sized shard and its global offset, zeroing any tail."""
    rows = (x.shape[0] + world - 1) // world
    start = rank * rows
    count = max(0, min(rows, x.shape[0] - start))
    if count == rows:
        return x[start : start + rows], start
    local = x.new_zeros((rows, *x.shape[1:]))
    local[:count].copy_(x[start : start + count])
    return local, start


def gather_rows(group, local, num_rows: int):
    """Concatenate row blocks; the result needs no full-output transpose."""
    local = local.contiguous()
    with group.use_symmetric_memory(
        group, disabled=not group.is_allocation_symmetric()
    ):
        gathered = torch.empty(
            (group.world_size * local.shape[0], *local.shape[1:]),
            dtype=local.dtype,
            device=local.device,
        )
    group.all_gather_into_tensor(gathered, local)
    return gathered[:num_rows]


def project(group, x, weight):
    """Compute every full-K BF16 dot product on its owning rank."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    local, _ = owned_rows(x, group.world_size, group.rank_in_group)
    output = bf16_gemm_dispatch(local, weight, None)
    return gather_rows(group, output, x.shape[0])
