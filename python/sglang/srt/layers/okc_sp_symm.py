"""Torch symmetric-memory fused AG+GEMM / GEMM+RS for Muse LayerNorm SP on SM90.

SM100 uses the CUTLASS collectives; elsewhere Muse marks its SP linears
``_sp_plain_collectives`` (NCCL all-gather / reduce-scatter around the GEMM).
``prepare`` runs once after weight load on every TP rank: it runs both fused ops at
the largest prefill chunk against the plain path, which also allocates the
symmetric workspaces before the KV cache is sized. The all-gather half (qkv) and
the reduce-scatter half (o_proj) get separate verdicts, each agreed by every rank;
a half's plain flags are cleared only when it passes, otherwise that half keeps
stock NCCL.
SGLANG_OKC_SP_TORCH_FUSED=0 turns both halves off; SGLANG_OKC_SP_TORCH_FUSED_RS=0
keeps the reduce-scatter half on plain NCCL with no RS self-test.
"""

import logging
import math
import os
import time
from typing import List, Tuple

import torch

from sglang.srt.layers import layernorm_sp

logger = logging.getLogger(__name__)

_ENV = "SGLANG_OKC_SP_TORCH_FUSED"
_ENV_RS = "SGLANG_OKC_SP_TORCH_FUSED_RS"
# Default for _ENV_RS: "1" tests and may fuse the RS half, "0" keeps it plain NCCL.
_RS_DEFAULT = "1"
# Hard cap on max|err| / max|ref|: a misplaced chunk gives about 1, rounding about 1e-2.
_REL_CAP = 5e-2
# The fused output may be at most this many times further from the FP32 reference
# than the plain NCCL path, plus one ulp of max|ref| (summation order only).
_NCCL_RATIO = 1.5
# Set by prepare(); logged again by announce_first_prefill(), then cleared.
_verdict = None


def requested() -> bool:
    return (
        os.environ.get(_ENV, "1") != "0"
        and layernorm_sp._HAS_TORCH_SYMM_MEM_FUSED
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
    )


def rs_requested() -> bool:
    """Whether the GEMM + reduce-scatter half is offered to the self-test at all."""
    return os.environ.get(_ENV_RS, _RS_DEFAULT) != "0"


def _max_tokens(world: int) -> int:
    """Largest SP pass: the workspace cannot grow inside a captured prefill graph."""
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import (
        get_exec,
        get_schedule,
        max_prefill_buffer_tokens,
    )

    schedule = get_schedule()
    tokens = max(
        schedule.chunked_prefill_size or 0,
        schedule.max_prefill_tokens or 0,
        max_prefill_buffer_tokens(),
    )
    config = get_exec().graph.cuda_graph_config
    prefill = config.prefill if config is not None else None
    if prefill is not None and prefill.backend != Backend.DISABLED:
        tokens = max([tokens, prefill.max_bs or 0, *(prefill.bs or ())])
    tokens = tokens if tokens > 0 else 16384
    return -(-tokens // world) * world


def _rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    scale = ref.float().abs().max().clamp_min(1e-30)
    return float((got.float() - ref.float()).abs().max() / scale)


def _ulp_rel(ref32: torch.Tensor, dtype) -> float:
    """One ``dtype`` ulp at max|ref|, relative to max|ref|."""
    peak = float(ref32.abs().max())
    if not peak > 0.0:
        return 0.0
    return torch.finfo(dtype).eps * 2.0 ** math.floor(math.log2(peak)) / peak


def _matmul_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x @ weight.T in full FP32 on the same low-precision inputs (no TF32)."""
    saved = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return x.float() @ weight.float().t()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved


def _judge(got, plain, ref32, dtype) -> Tuple[bool, str]:
    """Fused passes if it is no further from FP32 than NCCL is, up to rounding."""
    if not bool(torch.isfinite(got).all()):
        return False, "non-finite fused output"
    fused_err, nccl_err = _rel(got, ref32), _rel(plain, ref32)
    ulp = _ulp_rel(ref32, dtype)
    ok = fused_err <= _REL_CAP and fused_err <= _NCCL_RATIO * nccl_err + ulp
    ratio = fused_err / nccl_err if nccl_err > 0 else float("inf") if fused_err > 0 else 1.0
    return ok, (
        f"fused err {fused_err:.2e}, nccl err {nccl_err:.2e}, ratio {ratio:.2f} "
        f"(limit {_NCCL_RATIO:g} x nccl + ulp {ulp:.1e}, cap {_REL_CAP:g})"
    )


def _fused_ag(shard, weight, name):
    return torch.ops.symm_mem.fused_all_gather_matmul(
        shard, [weight.t()], gather_dim=0, group_name=name
    )[1][0]


def _fused_rs(x, weight, name):
    return torch.ops.symm_mem.fused_matmul_reduce_scatter(
        x, weight.t(), "sum", scatter_dim=0, group_name=name
    )


def _err(exc: Exception) -> str:
    return f"ERROR {type(exc).__name__}: {str(exc)[-300:]}"


@torch.no_grad()
def _ag_selftest(group, qkv, tokens: int) -> Tuple[bool, str]:
    """Fused AG+GEMM vs NCCL all-gather + GEMM: bitwise, or the FP32 rule."""
    try:
        world, rank = group.world_size, group.rank_in_group
        gen = torch.Generator(device=qkv.weight.device)
        gen.manual_seed(20261115 + rank)
        shard = torch.randn(
            tokens // world, qkv.weight.shape[1], generator=gen, device=qkv.weight.device
        ).to(qkv.weight.dtype)
        gathered = torch.empty(
            (tokens, shard.shape[1]), dtype=shard.dtype, device=shard.device
        )
        group.all_gather_into_tensor(gathered, shard)
        plain = qkv.quant_method.apply(qkv, gathered, None)
        got = _fused_ag(shard, qkv.weight, group.device_group.group_name)
        if not bool(torch.isfinite(got).all()):
            return False, "non-finite fused output"
        exact = _rel(got, plain)
        if exact == 0.0:
            return True, "bitwise equal to NCCL AG + GEMM"
        ok, note = _judge(got, plain, _matmul_fp32(gathered, qkv.weight), qkv.weight.dtype)
        return ok, f"rel to NCCL {exact:.2e}; {note}"
    except Exception as exc:
        return False, _err(exc)


@torch.no_grad()
def _rs_selftest(group, o_proj, tokens: int) -> Tuple[bool, str]:
    """Fused GEMM+RS and NCCL's BF16 GEMM + RS, both against an FP32 GEMM + FP32 RS."""
    try:
        world, rank = group.world_size, group.rank_in_group
        rows = tokens // world
        gen = torch.Generator(device=o_proj.weight.device)
        gen.manual_seed(20261118 + rank)
        x = torch.randn(
            tokens, o_proj.weight.shape[1], generator=gen, device=o_proj.weight.device
        ).to(o_proj.weight.dtype)
        full = o_proj.quant_method.apply(o_proj, x, None)
        plain = full.new_empty((rows, full.shape[1]))
        group.reduce_scatter_tensor(plain, full)
        del full
        full32 = _matmul_fp32(x, o_proj.weight)
        ref32 = full32.new_empty((rows, full32.shape[1]))
        # Plain torch NCCL on the device group: FP32 sum, no sglang dispatch layer.
        torch.distributed.reduce_scatter_tensor(ref32, full32, group=group.device_group)
        del full32
        got = _fused_rs(x, o_proj.weight, group.device_group.group_name)
        return _judge(got, plain, ref32, o_proj.weight.dtype)
    except Exception as exc:
        return False, _err(exc)


@torch.no_grad()
def _graph_half(group, label: str, run) -> Tuple[bool, str]:
    """Capture one fused op in a CUDA graph and replay it, as BCG prefill does.

    Every rank votes on its capture before any rank replays, so a rank whose capture
    failed never leaves its peers waiting inside a replayed collective.
    """
    graph = out = None
    note = ""
    try:
        eager = run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            out = run()
    except Exception as exc:
        graph, note = None, _err(exc)
    if not _vote(group, [graph is not None])[0]:
        return False, f"{label} capture failed{' here: ' + note if note else ' on a peer'}"
    try:
        graph.replay()
        torch.cuda.synchronize()
        rel = _rel(out, eager)
        ok = bool(torch.isfinite(out).all()) and rel <= _REL_CAP
        return ok, f"{label} rel {rel:.2e}"
    except Exception as exc:
        return False, f"{label} replay {_err(exc)}"


def _graph_selftest(group, qkv, o_proj, tokens: int, do_ag: bool, do_rs: bool):
    """Per-half graph capture test; ``do_*`` must be the same on every rank."""
    name = group.device_group.group_name
    ag_ok = rs_ok = False
    notes = []
    try:
        device = qkv.weight.device
        gen = torch.Generator(device=device)
        gen.manual_seed(20261117 + group.rank_in_group)
        shard = torch.randn(
            tokens // group.world_size, qkv.weight.shape[1], generator=gen, device=device
        ).to(qkv.weight.dtype)
        x = torch.randn(
            tokens, o_proj.weight.shape[1], generator=gen, device=device
        ).to(o_proj.weight.dtype)
    except Exception as exc:
        shard = x = None
        notes.append(_err(exc))
    if do_ag:
        ag_ok, note = _graph_half(group, "AG", lambda: _fused_ag(shard, qkv.weight, name))
        notes.append(note)
    if do_rs:
        rs_ok, note = _graph_half(group, "RS", lambda: _fused_rs(x, o_proj.weight, name))
        notes.append(note)
    return ag_ok, rs_ok, f"graph T {tokens}: {', '.join(notes)}"


def _vote(group, flags: List[bool]) -> List[bool]:
    """Elementwise MIN of ``flags`` over the TP ranks on the CPU group; never raises."""
    try:
        flag = torch.tensor([1 if f else 0 for f in flags], dtype=torch.int32)
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
        return [bool(v) for v in flag.tolist()]
    except Exception as exc:
        logger.warning("[sp-symm] vote failed: %s; plain NCCL kept", _err(exc))
        return [False] * len(flags)


def _eligible(linears) -> bool:
    """The conditions sp_fused_matmul_eligible applies once the plain flag is gone."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return bool(linears) and all(
        isinstance(linear.quant_method, UnquantizedLinearMethod)
        and linear.bias is None
        and linear.weight.dtype in (torch.bfloat16, torch.float16)
        for linear in linears
    )


def _word(ok: bool, wanted: bool = True) -> str:
    return "OFF" if not wanted else "PASS" if ok else "FAIL"


def prepare(*, ag_linears: list, rs_linears: list, qkv, o_proj) -> Tuple[bool, bool]:
    """Per half, clear ``_sp_plain_collectives`` only if every TP rank passes that half.

    ``ag_linears`` are column-parallel (fused all-gather + GEMM), ``rs_linears``
    row-parallel (fused GEMM + reduce-scatter). Never raises; any local error is a
    FAIL vote for the half it hit.
    """
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    t0 = time.time()
    ag_ok = rs_ok = False
    ag_req, rs_req = bool(ag_linears), bool(rs_linears)
    notes: List[str] = []
    try:
        do_ag, do_rs = _eligible(ag_linears), _eligible(rs_linears)
        for label, req, do in (("AG", ag_req, do_ag), ("RS", rs_req, do_rs)):
            if not req:
                notes.append(f"{label} not requested: plain NCCL, no self-test")
            elif not do:
                notes.append(f"{label} skipped: a participant linear is biased or not bf16/fp16")
        tokens = _max_tokens(group.world_size)
    except Exception as exc:
        do_ag = do_rs = False
        notes.append(_err(exc))
    if do_ag or do_rs:
        try:
            mem0 = torch.cuda.mem_get_info()[0]
        except Exception:
            mem0 = None
        if do_ag:
            ag_ok, note = _ag_selftest(group, qkv, tokens)
            notes.append(f"T {tokens} AG: {note}")
        if do_rs:
            rs_ok, note = _rs_selftest(group, o_proj, tokens)
            notes.append(f"T {tokens} RS: {note}")
        try:
            torch.cuda.synchronize()
        except Exception as exc:
            ag_ok = rs_ok = False
            notes.append(_err(exc))
        # Every eligible half runs its graph test on every rank, whatever its eager result,
        # so no rank skips a collective another rank runs.
        graph_ag, graph_rs, graph_note = _graph_selftest(
            group, qkv, o_proj, 32 * group.world_size, do_ag, do_rs
        )
        ag_ok, rs_ok = ag_ok and graph_ag, rs_ok and graph_rs
        notes.append(graph_note)
        try:
            torch.cuda.empty_cache()
            if mem0 is not None:
                held = (mem0 - torch.cuda.mem_get_info()[0]) / 2**20
                notes.append(f"held {held:.0f} MiB")
        except Exception:
            pass
    ag_on, rs_on = _vote(group, [ag_ok, rs_ok])
    for linear in ag_linears if ag_on else ():
        linear._sp_plain_collectives = False
    for linear in rs_linears if rs_on else ():
        linear._sp_plain_collectives = False
    path = f"AG {'fused' if ag_on else 'plain NCCL'}, RS {'fused' if rs_on else 'plain NCCL'}"
    global _verdict
    _verdict = (
        f"self-test AG {_word(ag_on, ag_req)}, RS {_word(rs_on, rs_req)} (all ranks) -> {path}; "
        f"rank {group.rank_in_group}: {'; '.join(notes)}"
    )
    local_ok = (ag_ok or not ag_req) and (rs_ok or not rs_req)
    if group.rank_in_group == 0 or not local_ok:
        logger.warning(
            "[sp-symm] self-test AG %s, RS %s (all ranks; this rank %d: AG %s, RS %s, "
            "%.1f s) -> %s: %s",
            _word(ag_on, ag_req),
            _word(rs_on, rs_req),
            group.rank_in_group,
            _word(ag_ok, ag_req),
            _word(rs_ok, rs_req),
            time.time() - t0,
            path,
            "; ".join(notes),
        )
    return ag_on, rs_on


def announce_first_prefill() -> None:
    """Repeat the startup verdict once at the first prefill; the judge elides mid-startup logs."""
    global _verdict
    if _verdict is None:
        return
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().tp_group.rank_in_group == 0:
        logger.warning("[sp-symm] at the first prefill: %s", _verdict)
    _verdict = None
