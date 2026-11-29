from __future__ import annotations
import contextlib
import functools
import logging
from typing import NamedTuple, Optional, Sequence
import torch
from sglang.srt.layers.communication.muse_spark_collectives import (
    pynccl_on,
    tp_vote,
)
logger = logging.getLogger(__name__)
MIN_ROWS = 513
BASE_SELF_TEST_ROWS = (4096, 4099, 8192, 16384)
BATCH1_MIN_ROWS = 2049
_b1_small = False
RS_TEST_EXTRA_ROWS = 224
_disabled = False
_rs_disabled = False
_nv = None
_force_off, _probe_open = False, True
_rs_err_ratio: Optional[float] = None
_split_live, _split_state = False, ""
SPLIT_MIN_ROWS, SPLIT_FREE_SMS = 1536, 2
_verified_rows: frozenset = frozenset()
_sp_state = "OFF"
@functools.cache
def sp_env() -> bool:
    from sglang.srt.environ import envs
    return envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_SP.get()
@functools.cache
def rs_env() -> bool:
    from sglang.srt.environ import envs
    return envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_SP_RS.get()
def self_test_rows(chunked_prefill_size) -> tuple:
    rows = set(BASE_SELF_TEST_ROWS) | {MIN_ROWS}
    if chunked_prefill_size is not None and int(chunked_prefill_size) >= MIN_ROWS:
        rows |= {int(chunked_prefill_size), int(chunked_prefill_size) + RS_TEST_EXTRA_ROWS}
    return tuple(sorted(rows))
def decide(*, is_extend: bool, num_rows: int, num_requests: Optional[int], tp_size: int, capturing: bool,
           attn_dp: bool) -> bool:
    if _force_off or _disabled or not is_extend or capturing or attn_dp or tp_size not in (4, 8) or num_rows < MIN_ROWS:
        return False
    return num_requests is not None and (
        num_requests >= 2 or num_rows in _verified_rows or num_rows >= BATCH1_MIN_ROWS or _b1_small
    )
def decide_rs(*, sp: bool, num_requests: Optional[int]) -> bool:
    return sp and rs_env() and not _rs_disabled and num_requests is not None and num_requests >= 1
class RowBlock(NamedTuple):
    start: int
    end: int
    rows_per_rank: int
def row_block(num_rows: int, world_size: int, rank: int) -> RowBlock:
    rows_per_rank = -(-num_rows // world_size)
    start = min(rank * rows_per_rank, num_rows)
    return RowBlock(start=start, end=min(start + rows_per_rank, num_rows), rows_per_rank=rows_per_rank)
def exact_row_shard(full: torch.Tensor, *, world_size: int, rank: int) -> torch.Tensor:
    b = row_block(full.shape[0], world_size, rank)
    if b.end - b.start == b.rows_per_rank:
        return full[b.start : b.end]
    return torch.nn.functional.pad(full[b.start : b.end], (0, 0, 0, b.rows_per_rank - (b.end - b.start)))
def moe_dest(m: int, k: int):
    """C2a: the MoE finalize's output buffer = this rank's NVLS RS input, when reduce_to_rows will take the NVLS branch."""
    nv = _nv
    if nv is None or not nv.fits(m, k):
        return None
    return nv.buffer(m, k)[:m]
def reduce_to_rows(full: torch.Tensor, *, group) -> torch.Tensor:
    nv = _nv
    if nv is not None and full.dtype == torch.bfloat16 and full.dim() == 2 and nv.fits(full.shape[0], full.shape[1]):
        return nv.rows(full)
    return exact_row_shard(group.all_reduce(full), world_size=group.world_size, rank=group.rank_in_group)
def compare_level(got, full, n: int, block) -> int:
    level = 0
    for g, f in zip(got, full):
        if f is None:
            continue
        g, f = g[:n].float(), f[block.start : block.end].float()
        if g.shape != f.shape or not bool(torch.isfinite(g).all()) or not bool(torch.isfinite(f).all()):
            return 2
        if torch.equal(g, f):
            continue
        scale = float(f.abs().max()) if f.numel() else 0.0
        if float((g - f).abs().max()) > scale / 100:
            return 2
        level = 1
    return level
def self_test(*, group, ops: Sequence[tuple], rows: Optional[Sequence[int]] = None) -> bool:
    global _disabled, _verified_rows, _sp_state, MIN_ROWS
    if rows is None:
        from sglang.srt.runtime_context import get_schedule
        rows = self_test_rows(get_schedule().chunked_prefill_size)
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    report, exact, total, first_bad = [], 0, 0, ""
    levels = dict.fromkeys(rows, 0)
    for name, fn, in_features, dtype in ops:
        gen = torch.Generator(device=device).manual_seed(0)
        for m in rows:
            try:
                x = torch.randn(m, in_features, generator=gen, device=device).to(dtype)
                block = row_block(m, group.world_size, group.rank_in_group)
                n = block.end - block.start
                shard = exact_row_shard(x, world_size=group.world_size, rank=group.rank_in_group).contiguous()
                full, got, again = fn(x), fn(shard), fn(shard)
                full, got, again = (full, got, again) if isinstance(full, tuple) else ((full,), (got,), (again,))
                level = compare_level(got, full, n, block)
                if level < 2 and not all(f is None or torch.equal(a, g) for a, g, f in zip(again, got, full)):
                    level = 2
                del x, full, shard, got, again
            except Exception as e:  # noqa: BLE001 - any failure (incl. OOM) votes the path off
                level = 2
                report.append(f"{name}@{m} raised {type(e).__name__}")
            total += 1
            exact += level == 0
            if level:
                report.append(f"{name}@{m}:{'tol' if level == 1 else 'FAIL'}")
            if level == 2 and (not first_bad or m >= BASE_SELF_TEST_ROWS[0] > int(first_bad.split("@")[1])):
                first_bad = f"{name}@{m}"
            levels[m] = max(levels[m], level)
    vote = tp_vote([levels[m] for m in rows] + [-exact], group=group)
    voted, exact = dict(zip(rows, vote[:-1])), int(-vote[-1])
    bad = [m for m in rows if voted[m] > 1]
    narrow = bool(bad) and max(bad) < BASE_SELF_TEST_ROWS[0] and any(m > max(bad) for m in rows)
    passed = not bad or narrow
    if narrow:
        MIN_ROWS = min(m for m in rows if m > max(bad))
    keep = [m for m in rows if m >= MIN_ROWS] if passed else []
    _disabled = not passed
    _verified_rows = frozenset(keep)
    label = "bitwise" if keep and max(voted[m] for m in keep) == 0 else "tol"
    _sp_state = (f"{label} {exact}/{total}" + (f" min_rows {MIN_ROWS}" if narrow else "") if passed
                 else f"OFF {first_bad or 'other rank'}")
    logger.info("prefill SP self-test %s: %s", _sp_state, ", ".join(report) or "all bitwise")
    _record_xray()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return passed
@contextlib.contextmanager
def fp32_split_k():
    matmul = torch.backends.cuda.matmul
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        yield
        return
    prev = matmul.allow_bf16_reduced_precision_reduction
    matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = prev
def fp32_split_k_gemm(x, weight):
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    with fp32_split_k():
        return bf16_gemm_dispatch(x, weight, None)
def shard_ops(layer, *, final_norm) -> list:
    moe = layer.mlp
    hidden = moe.gate.weight.shape[1]
    pool, unpool = moe.pre_expert_proj.weight, moe.post_expert_proj.weight
    ops = [
        ("router", moe.gate.forward_split2
         if moe.gate.weight.dtype == torch.float32 and torch.cuda.get_device_capability()[0] == 9
         else lambda x: moe.gate(x.float()), hidden, torch.bfloat16),
        ("pooler", lambda x: fp32_split_k_gemm(x, pool), pool.shape[1], pool.dtype),
        ("unpooler", lambda x: fp32_split_k_gemm(x, unpool), unpool.shape[1], unpool.dtype),
        ("input_norm", lambda x: layer.self_attn_input_norm(x.float()), hidden, torch.bfloat16),
        ("final_norm", final_norm, hidden, torch.bfloat16),
    ]
    if moe.pre_expert_norm is not None:  # applied on own rows before the gather (muse_spark _forward_experts)
        ops.append(("pre_expert_norm", moe.pre_expert_norm, moe.pre_expert_norm.hidden_size, torch.bfloat16))
    for name, boundary in (("attn_boundary", layer._fused_attn_boundary), ("ffn_boundary", layer._fused_ffn_boundary)):
        if boundary is not None:
            ops.append((name, lambda x, b=boundary: b(x.float(), x.flip(-1).contiguous(),
                                                      branch_dtype=layer.operator_dtype), hidden, torch.bfloat16))
    return ops
def _record_xray() -> None:
    from sglang.srt.layers.muse_spark.muse_spark_xray import record
    rs = "off" if not rs_env() else "OFF-voted" if _rs_disabled else "on"
    if _nv is not None:
        rs = f"NVL {_nv._state}"
    if rs == "on" and _rs_err_ratio is not None:
        rs += f" err={_rs_err_ratio:.2f}xAR"
    record("prefill-sp", f"on {_sp_state} rs={rs} verified M={sorted(_verified_rows)}" if not _disabled else _sp_state)
def rs_agreement_test(*, group, widths: Sequence[int] = (8192, 4096)) -> bool:
    """x_d8b: the NCCL RS path is gone (OFF-voted on every judged node): NVLS rows if voted on, else AR + exact shard."""
    global _rs_disabled
    _rs_disabled = True
    nvlsrs_setup(group=group, widths=widths)
    _record_xray()
    return False
def nvlsrs_setup(*, group, widths: Sequence[int] = (8192, 4096)) -> bool:
    global _nv
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_schedule
    _nv = None
    if not envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_SP_NVLSRS.get() or group.world_size not in (4, 8):
        return False
    try:
        from sglang.srt.layers.communication import muse_spark_nvlsrs as nv
    except Exception:  # noqa: BLE001 - same files on every rank: a symmetric skip
        return False
    from sglang.srt.distributed.device_communicators.pynccl_allocator import use_symmetric_memory
    from sglang.srt.layers.dp_attention import is_allocation_symmetric
    chunk = get_schedule().chunked_prefill_size
    chunk = int(chunk) if chunk is not None and int(chunk) >= MIN_ROWS else 8192
    top, w = chunk + RS_TEST_EXTRA_ROWS, group.world_size
    device = torch.device("cuda", torch.cuda.current_device())
    def stock_ar(t):
        with pynccl_on(group):
            return group.all_reduce(t)
    def ar32(t):
        with pynccl_on(group):
            if group.pynccl_comm is not None:
                group.pynccl_comm.all_reduce(t)
            else:
                torch.distributed.all_reduce(t, group=group.device_group)
    def stock_rows(t):
        with pynccl_on(group):
            return exact_row_shard(group.all_reduce(t), world_size=w, rank=group.rank_in_group)
    def alloc(m, k, sym):
        with use_symmetric_memory(group, disabled=not (sym and is_allocation_symmetric())):
            return torch.empty(m, k, dtype=torch.bfloat16, device=device)
    try:
        live = nv.setup(group, max_bytes=nv.rows_per_rank(top, w) * w * max(widths) * 2, vote=tp_vote) and nv.self_test(
            group=group, vote=tp_vote, stock_ar=stock_ar, ar32=ar32, stock_rows=stock_rows, alloc=alloc,
            cases=tuple((m, k) for k in widths for m in sorted({MIN_ROWS, 4096, chunk, top})),
            timed=tuple((top, k) for k in widths))
    except Exception as e:  # noqa: BLE001 - a raise inside a vote stage is caught there; this is the last net
        live = False
        logger.warning("Muse nvlsrs (SP): setup raised %s |end", type(e).__name__)
    if live:
        _nvlsag_setup(nv, group, sorted({MIN_ROWS, 4096, chunk, top}))
        live = nv._live
    _nv = nv if live else None
    _record_xray()
    torch.cuda.empty_cache()
    return live
def _nvlsag_setup(nv, group, ms) -> None:
    """D8 NVLSAG: only after B voted ON. Stock = the original layernorm_sp gathers; on ON, the SP gathers route to nv."""
    from sglang.srt.environ import envs
    from sglang.srt.layers import layernorm_sp as ln
    if not envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_SP_NVLSAG.get():
        return
    w, g0, m0 = group.world_size, ln.sp_exit_gather, ln.sp_exit_gather_many
    try:
        kinds = nv.ag_self_test(group=group, vote=tp_vote, stock_g=lambda t: g0(t, t.shape[0] * w),
                                stock_m=lambda ts: m0(ts, ts[0].shape[0] * w), rows=[-(-m // w) for m in ms])
    except Exception as e:  # noqa: BLE001 - every stage votes inside; this is the last net
        kinds = frozenset()
        logger.warning("Muse nvlsag (SP): setup raised %s |end", type(e).__name__)
    if "g" in kinds:
        ln._AGMM[:] = [lambda h, n, mm, w: nv.gather_qkv(h, n, mm, w, vote=tp_vote, group=group)]  # E1a (T2)
        ln.sp_exit_gather = lambda h, num_tokens: (
            nv.gather(h)[:num_tokens] if h.dim() == 2 and h.shape[-1] == 8192 and h.dtype == torch.bfloat16
            and nv.ag_fits(h) else g0(h, num_tokens))
    if "m" in kinds:
        ln.sp_exit_gather_many = lambda ts, num_tokens: (
            tuple(g[:num_tokens] for g in nv.gather_many(ts)) if all(nv.ag_fits(t) for t in ts) else m0(ts, num_tokens))
