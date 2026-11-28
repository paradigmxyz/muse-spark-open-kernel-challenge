# Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): new file. Sequence-split residual stream for
# prefill chunks: each TP rank keeps 1/tp of the rows between the layer's collectives. From FP32_MIN_TOKENS rows its sums
# are FP32 (below). Patch RTG (Nov 17).
# Prefill taps on own rows (patch TAPS, Nov 18).
# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
from __future__ import annotations
import logging
import os
from typing import TYPE_CHECKING, Optional
import torch
if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
logger = logging.getLogger(__name__)
# From SEQ_SPLIT_MIN_TOKENS rows stock's sums run on NCCL, as do the path's. Below it only the FP32 band runs.
SEQ_SPLIT_MIN_TOKENS = 2304
MIN_ROWS_PER_RANK = 192
# FP32 band: FP32_MIN_TOKENS <= T < SEQ_SPLIT_MIN_TOKENS. Each reduce-scatter sums every element once in FP32 and rounds
# it once to BF16, as custom all-reduce does; the gathers copy bits.
FP32_MIN_TOKENS = 512
_RS_TUNING = (64, 1024)
_AG_TUNING = (128, 512)
def shapes_supported(
    group: Optional[GroupCoordinator], hidden: torch.Tensor, expert_width: int
) -> bool:
    from sglang.srt.layers.communication.muse_spark_gemm_ag import _stock_sum_is_nccl
    if group is None or group.world_size not in (4, 8):
        return False
    t = hidden.shape[0]
    if not (
        hidden.dim() == 2
        and hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and hidden.is_contiguous()
        and t % group.world_size == 0
        and torch.cuda.get_device_capability(hidden.device)[0] == 9
    ):
        return False
    expert_like = hidden.new_empty((t, expert_width))
    if t < SEQ_SPLIT_MIN_TOKENS:
        return _fp32_band_ok(group, hidden, expert_like)
    if t // group.world_size < MIN_ROWS_PER_RANK:
        return False
    return _stock_sum_is_nccl(group, hidden) and _stock_sum_is_nccl(group, expert_like)
def _stock_sum_is_custom_or_nccl(group: GroupCoordinator, x: torch.Tensor) -> bool:
    if group.is_symmetric_memory_enabled() or group._can_use_flashinfer_allreduce(x):
        return False
    return group._resolve_outplace_all_reduce_method(x) in ("ca", "pynccl", None)
def _fp32_band_ok(group: GroupCoordinator, hidden: torch.Tensor, expert_like: torch.Tensor) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    t = hidden.shape[0]
    ca = group.ca_comm
    if not (
        FP32_MIN_TOKENS <= t < SEQ_SPLIT_MIN_TOKENS
        and isinstance(ca, CustomAllReduceV2)
        and not ca.disabled
        and ca.has_multicast
        and ca.pull_enabled
        and ca.config.num_push_blocks > max(_AG_TUNING[0], 1)
        and _RS_TUNING[0] <= ca.config.num_pull_blocks
    ):
        return False
    shard = (t // group.world_size) * hidden.shape[1] * hidden.element_size()
    return (
        _block_rows(group, hidden) > 0
        and shard <= ca.max_push_size
        and _stock_sum_is_custom_or_nccl(group, hidden)
        and _stock_sum_is_custom_or_nccl(group, expert_like)
    )
def _block_rows(group: GroupCoordinator, x: torch.Tensor) -> int:
    row_bytes = x.shape[1] * x.element_size() * group.world_size
    return group.ca_comm.max_pull_size // row_bytes // 8 * 8
_REGISTERED = set()
def _sp_collective(group: GroupCoordinator):
    from sglang.kernels.ops.communication import sp_collective
    ca = group.ca_comm
    if id(ca.obj) not in _REGISTERED:
        sp_collective.register_comm(ca.obj)
        _REGISTERED.add(id(ca.obj))
    return sp_collective
def _in_fp32_band(rows: int, x: torch.Tensor) -> bool:
    return rows < SEQ_SPLIT_MIN_TOKENS and x.dtype == torch.bfloat16 and x.is_cuda
def warm_fp32_band(
    group: Optional[GroupCoordinator], hidden_size: int, expert_width: int, num_experts: int, device
) -> bool:
    if group is None or group.world_size not in (4, 8):
        return False
    t = -(-FP32_MIN_TOKENS // group.world_size) * group.world_size
    hidden = torch.zeros((t, hidden_size), dtype=torch.bfloat16, device=device)
    if not _fp32_band_ok(group, hidden, hidden.new_empty((t, expert_width))):
        return False
    own = reduce_scatter_rows(group, hidden)
    all_gather_rows(group, own)
    all_gather_router_logits(group, torch.zeros((t // group.world_size, num_experts), dtype=torch.float32, device=device))
    torch.cuda.synchronize(device)
    return True
def own_rows(group: GroupCoordinator, x: torch.Tensor) -> torch.Tensor:
    m = x.shape[0] // group.world_size
    start = group.rank_in_group * m
    return x[start : start + m]
# Patch TAPS (MSOKC_TAPS=0: off, read once): prefill taps stay on own rows from TAPS_MIN rows (the fewest the drafter's
# projection reads on own rows); TAPS_OWN holds the last such taps and their group.
TAPS = os.environ.get("MSOKC_TAPS", "1") != "0"
TAPS_MIN = 4096
TAPS_OWN = []
def gather_own(group: GroupCoordinator, x: torch.Tensor) -> torch.Tensor:
    group.all_gather_into_tensor(x, own_rows(group, x))  # in place (MEMT)
    return x
TAPC = os.environ.get("MSOKC_TAPC", "1") != "0"
TAPC_ROWS = 32
def reduce_scatter_rows(group: GroupCoordinator, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        (x.shape[0] // group.world_size, *x.shape[1:]), dtype=x.dtype, device=x.device
    )
    if _in_fp32_band(x.shape[0], x):
        # Stage the partial in the pull buffer, then sum this rank's rows by the multimem read: FP32, one rounding. Each rank's rows
        # stay one run of at most _block_rows rows.
        ca = group.ca_comm
        sp = _sp_collective(group)
        world, m = group.world_size, out.shape[0]
        base = 2 * world * ca.max_push_size
        parts = x.view(world, m, -1)
        step = _block_rows(group, x)
        for start in range(0, m, step):
            rows = min(step, m - start)
            staged = ca._symm_tensor[base : base + world * rows * x.shape[1] * x.element_size()].view(x.dtype)
            staged.view(world, rows, -1).copy_(parts[:, start : start + rows])
            sp.reduce_scatter_pull(
                world,
                staged,
                out[start : start + rows],
                input_mc_ptr=ca._push_multicast_ptr + base,
                tuning=sp.Tuning(*_RS_TUNING),
            )
        return out
    group.reduce_scatter_tensor(out, x.contiguous())
    return out
def all_gather_rows(group: GroupCoordinator, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        (x.shape[0] * group.world_size, *x.shape[1:]), dtype=x.dtype, device=x.device
    )
    if _in_fp32_band(out.shape[0], x):
        sp = _sp_collective(group)
        sp.all_gather(group.world_size, x.contiguous(), out, tuning=sp.Tuning(*_AG_TUNING))
        return out
    group.all_gather_into_tensor(out, x.contiguous())
    return out
def all_gather_router_logits(group: GroupCoordinator, x: torch.Tensor) -> torch.Tensor:
    """The router logits [T / tp, E] FP32 of every rank in order; in the FP32 band they move as raw bits."""
    rows = x.shape[0] * group.world_size
    if (
        x.dtype == torch.float32
        and x.is_cuda
        and rows < SEQ_SPLIT_MIN_TOKENS
        and x.dim() == 2
        and (x.shape[1] * x.element_size()) % 16 == 0
    ):
        x = x.contiguous()
        out = torch.empty((rows, x.shape[1]), dtype=x.dtype, device=x.device)
        sp = _sp_collective(group)
        sp.all_gather(
            group.world_size, x.view(torch.bfloat16), out.view(torch.bfloat16), tuning=sp.Tuning(*_AG_TUNING)
        )
        return out
    return all_gather_rows(group, x)
def gemm_local_rows_ag(
    group: GroupCoordinator, x_local: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    local = bf16_gemm_dispatch(x_local, weight, None)
    return all_gather_rows(group, local)
def reduce_scatter_gemm_local_rows(
    group: GroupCoordinator, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    summed = reduce_scatter_rows(group, x)
    return bf16_gemm_dispatch(summed, weight, None)
# Part M4 (MSOKC_M4=0: off): 16,384-row expert sums by multimem reads (FP32, one rounding) in 4 bands on stream X,
# each band's unpooler and FFN boundary on main beside the next pull.
_m4 = []
def m4_setup(group) -> None:
    from torch._C._distributed_c10d import _SymmetricMemory as SM
    from sglang.srt.layers.communication.muse_spark_ce import _agreed
    ca, buf = group.ca_comm, None
    if group.world_size != 8 or not _agreed(group, os.environ.get("MSOKC_M4", "1") != "0" and getattr(ca, "has_multicast", 0)
                                            and not ca.disabled and ca.pull_enabled and ca.config.num_pull_blocks >= 32):
        return
    try:
        buf = SM.empty_strided_p2p((2**27,), [1], torch.uint8, ca.device, ca.group.group_name)
    except Exception as e:
        logger.warning("M4: %s", e)
    if _agreed(group, buf is not None):
        mc = int(SM.rendezvous(buf).multicast_ptr)
        if _agreed(group, mc != 0):
            b, sp = buf.view(torch.bfloat16).view(16384, -1), _sp_collective(group)
            try:
                sp._jit_module(8)
            except Exception as e:
                logger.warning("M4: %s", e)
                mc = 0
        if _agreed(group, mc != 0):
            sp.reduce_scatter_pull(8, b[:4096], b[:512].clone(), input_mc_ptr=mc, tuning=sp.Tuning(32, 1024))
            torch.cuda.synchronize()
            _m4[:] = [b, mc, torch.cuda.Stream(priority=-1), sp, ca.rank]
    logger.warning("M4 GPU %d: %s", ca.rank, "set up" if _m4 else "off")
def m4_ok(L, rows: int) -> bool:
    bd = L._fused_ffn_boundary
    return bool(_m4) and rows == 16384 and L.is_moe_layer and L.operator_dtype == torch.bfloat16 and bd is not None and bd.jit_selected()
def m4_block(L, x, router_input, stream):
    from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import fused_norm_residual
    from sglang.srt.layers.communication.muse_spark_ce import _gemm
    from sglang.srt.layers.muse_spark import muse_spark_grouped_moe as gm
    buf, mc, X, sp, me = _m4[:5]
    gm.M4_OUT[:] = [buf]
    out = L.mlp._forward_experts(x, router_input, seq_split=True)
    gm.M4_OUT.clear()
    if out.data_ptr() != buf.data_ptr():
        buf.copy_(out)
    if len(_m4) == 5:
        _m4.append(logger.warning("M4 GPU %d: on, experts wrote in place: %s", me, out.data_ptr() == buf.data_ptr()))
    n, w, cur = 512, buf.shape[1], torch.cuda.current_stream()
    sums, nxt, st, evs = buf.new_empty((4 * n, w)), stream.new_empty(stream.shape, dtype=buf.dtype), torch.empty_like(stream), []
    X.wait_stream(cur)
    with torch.cuda.stream(X):
        for k in range(4):
            # band k: rows me * 2048 + k * n; the kernel adds me * n
            sp.reduce_scatter_pull(8, buf[: 8 * n], sums[k * n : k * n + n], input_mc_ptr=mc + (me * 3 + k) * n * w * 2, tuning=sp.Tuning(32, 1024))
            evs.append(torch.cuda.Event())
            evs[k].record(X)
    kw = L._fused_ffn_boundary.jit_kernel_kwargs()  # forward_jit's call, a band at a time
    for k in range(4):
        r = slice(k * n, k * n + n)
        cur.wait_event(evs[k])
        fused_norm_residual(_gemm(sums[r], L.mlp.post_expert_proj.weight), stream[r], **kw, output=nxt[r], new_stream_out=st[r])
    cur.wait_stream(X)
    return st, nxt


# Patch RTG (MSOKC_RTG=0: the logits gather): each rank routes its own rows, then one gather moves the routes as int32 words;
# NCCL copies them bit for bit, so every rank holds the tensors stock's routing of all T rows writes. From SEQ_SPLIT_MIN_TOKENS rows.
_RTG_LOGGED = []


def rtg_enabled(group: GroupCoordinator, num_tokens: int) -> bool:
    if os.environ.get("MSOKC_RTG", "1") == "0" or num_tokens < SEQ_SPLIT_MIN_TOKENS:
        return False
    if not _RTG_LOGGED:
        _RTG_LOGGED.append(True)
        if group.rank_in_group == 0:
            logger.info("RTG on: prefill gathers routes, not router logits (MSOKC_RTG=0 turns it off)")
    return True


def pack_routes(scores: torch.Tensor, ids: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    if not (
        scores.dtype == torch.float32
        and ids.dtype == torch.int32
        and packed is not None
        and packed.dtype == torch.int32
        and scores.shape == ids.shape == packed.shape
    ):
        raise RuntimeError("RTG: unexpected routing outputs")
    return torch.cat((scores.contiguous().view(torch.int32), ids, packed), dim=1)


def all_gather_routes(group: GroupCoordinator, routes: torch.Tensor, top_k: int):
    out = all_gather_rows(group, routes)  # int32: always NCCL
    parts = out.view(out.shape[0], 3, top_k).permute(1, 0, 2).contiguous()
    return parts[0].view(torch.float32), parts[1], parts[2]
