# Copyright 2026 team maxgrev (Muse Spark Open Kernel Challenge). Licensed under the Apache License, Version 2.0.
# Modified by team maxgrev, Nov 2026: new file (patch CE). The scheme (copy-engine pushes into the peers' symmetric-memory
# buffers, one GEMM block a destination, a barrier a push step) and the shape of the helpers `_Buffers`, `_order` and the step
# loops follow ZhimaoL/sglang, commit b0a2c3433b, python/sglang/kernels/ops/muse_spark_v12/okc_patch/sp_tp_ce.py (Apache-2.0).
# Modified by team maxgrev, Nov 17 2026 (patch CE2): the default scatter is ``pull3``, a pull form of torch's fused scatter.
# Modified by team maxgrev, Nov 17 2026 (patch OPF): the whole o_proj on every GPU for the first layers.
# Modified by team maxgrev, Nov 17 2026 (patch OPF2): also at 2,304-16,383 rows (first-turn tails, grouped later turns).
from __future__ import annotations
import logging
import os
from typing import NamedTuple, Optional
import torch
logger = logging.getLogger(__name__)
AG_MIN_TOKENS = 6144
RS_MIN_TOKENS = 16384
RS_MULTIPLE = 512
CE_MAX_TOKENS = 16384
WORLD = 8
_state = None
_failed = False
_fused_ok = None
_workspace_done = False
_caps = None
NBUF = 3
CH_RS_ENTRY, CH_RS_READY, CH_RS_FREE = 4, 5, 6
class Plan(NamedTuple):
    ag: bool
    rs: bool
def mode() -> str:
    v = os.environ.get("MSOKC_CE", "1")
    return "off" if v == "0" else "mix" if v == "mix" else "pull3"
def _sig_ok() -> bool:
    global _caps
    if _caps is None:
        try:
            from torch._C._distributed_c10d import _SymmetricMemory
            from torch.distributed._symmetric_memory import reduce_partials
            pad = int(getattr(_SymmetricMemory, "signal_pad_size", 0) or 0)
            _caps = all(hasattr(_SymmetricMemory, n) for n in ("put_signal", "wait_signal", "barrier")) and (
                pad == 0 or pad >= (CH_RS_FREE + 1) * WORLD * 4
            )
        except Exception:
            _caps = False
        if not _caps:
            logger.warning("MSOKC_CE2: this torch lacks put_signal/wait_signal or reduce_partials; pull3 runs as mix.")
    return _caps
def _pull3() -> bool:
    return mode() == "pull3" and _sig_ok()
def _run(fn) -> None:
    fn()
def _reduce(partials: torch.Tensor) -> torch.Tensor:
    from torch.distributed._symmetric_memory import reduce_partials
    return reduce_partials(partials, dim=0, reduce_op="sum", output_dtype=partials.dtype, group_size=partials.shape[0])
def linear_supported(linear) -> bool:
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    return (
        isinstance(linear.quant_method, UnquantizedLinearMethod)
        and linear.bias is None
        and linear.weight.dtype == torch.bfloat16
    )
def _agreed(group, ok: bool) -> bool:
    flag = torch.tensor([int(ok)], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    return bool(flag.item())
class _Buffers:
    def __init__(self, buf, group_name: str, world: int, rows: int, hidden: int, pull3: bool = False):
        from torch.distributed import _symmetric_memory as symm_mem
        n = world * rows * hidden
        self.buf = buf
        self.hdl = symm_mem.rendezvous(buf, group_name)
        self.rank, self.world, self.rows, self.hidden = self.hdl.rank, self.hdl.world_size, rows, hidden
        if self.world != world:
            raise RuntimeError("symmetric memory world %d != TP world %d" % (self.world, world))
        self.g = [self.hdl.get_buffer(p, (n,), torch.bfloat16, 0) for p in range(world)]
        self.stream = torch.cuda.Stream(priority=-1)
        self.r = None
        if pull3:
            self.r = [self.hdl.get_buffer(p, (NBUF * rows * hidden,), torch.bfloat16, n) for p in range(world)]
            self.rs_streams = tuple(torch.cuda.Stream(priority=-1) for _ in range(3))
def _fused_available() -> bool:
    global _fused_ok
    if _fused_ok is None:
        try:
            import torch.distributed._symmetric_memory
            _fused_ok = hasattr(torch.ops.symm_mem, "fused_matmul_reduce_scatter") and hasattr(
                torch.ops.symm_mem, "fused_all_gather_matmul"
            )
        except Exception:
            _fused_ok = False
    return _fused_ok
def _size_workspace(group, rows: int, hidden: int) -> bool:
    from torch.distributed import _symmetric_memory as symm_mem
    if not hasattr(symm_mem, "get_symm_mem_workspace"):
        logger.info("MSOKC_CE: this torch has no get_symm_mem_workspace; the fused scatter sizes itself at its first call.")
        return True
    try:
        symm_mem.get_symm_mem_workspace(group.device_group.group_name, 2 * rows * hidden * 2)
    except Exception as e:
        logger.warning("MSOKC_CE: workspace sizing failed (%s: %s)", type(e).__name__, str(e)[:100])
        return False
    return True
def prepare(group, device, tokens: int, hidden: int) -> Optional[Plan]:
    global _state, _failed, _workspace_done
    if mode() == "off" or _failed or group.world_size != WORLD or not AG_MIN_TOKENS <= tokens <= CE_MAX_TOKENS:
        return None
    plan = Plan(True, tokens >= RS_MIN_TOKENS and tokens % RS_MULTIPLE == 0)
    pull3 = _pull3()
    if not pull3 and not _fused_available():
        return None
    need_buffers, need_workspace = _state is None, not pull3 and not _workspace_done
    if not (need_buffers or need_workspace):
        return plan
    if torch.cuda.is_current_stream_capturing():
        return None
    from torch.distributed import _symmetric_memory as symm_mem
    rows, buf, st = -(-CE_MAX_TOKENS // group.world_size), None, None
    if need_buffers:
        nbytes = (group.world_size + NBUF * pull3) * rows * hidden * 2
        try:
            buf = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
        except Exception as e:
            logger.warning("MSOKC_CE: allocation failed (%s: %s)", type(e).__name__, str(e)[:100])
        if _agreed(group, buf is not None):
            try:
                st = _Buffers(buf, group.device_group.group_name, group.world_size, rows, hidden, pull3)
            except Exception as e:
                logger.warning("MSOKC_CE: rendezvous failed (%s: %s)", type(e).__name__, str(e)[:100])
        ok = _agreed(group, st is not None)
    else:
        ok = True
    if ok and need_workspace:
        ok = _agreed(group, _size_workspace(group, rows, hidden))
        _workspace_done = ok
    if not ok:
        _failed = True
        logger.warning("MSOKC_CE: unavailable on some rank; using the sequence-split path (T1).")
        return None
    if st is not None:
        _state = st
        logger.info("MSOKC_CE: mode %s, %.0f MiB a rank of symmetric memory.", "pull3" if pull3 else "mix", st.buf.numel() / 2**20)
        if pull3 and st.rank == 0:
            logger.info("MSOKC_CE2: scatter pull3, signal channels %d-%d.", CH_RS_ENTRY, CH_RS_FREE)
    return plan
def _order(me: int, world: int):
    return [(me + s) % world for s in range(1, world)]
def _source(me: int, step: int, world: int) -> int:
    return (me - step) % world
def _slot(rank: int, rows: int, width: int) -> slice:
    return slice(rank * rows * width, (rank + 1) * rows * width)
def all_gather_matmul(group, shard: torch.Tensor, linear, st=None) -> torch.Tensor:
    st = st or _state
    S, K = shard.shape
    W, me, N = st.world, st.rank, linear.weight.shape[0]
    cur, X = torch.cuda.current_stream(), st.stream
    X.wait_stream(cur)
    shard = shard.contiguous()
    out = torch.empty((W * S, N), dtype=shard.dtype, device=shard.device)
    out[me * S : (me + 1) * S].copy_(linear.quant_method.apply(linear, shard, None))
    for step, dest in enumerate(_order(me, W), 1):
        with torch.cuda.stream(X):
            st.g[dest][_slot(me, S, K)].copy_(shard.view(-1))
            st.hdl.barrier(channel=0)
        done = torch.cuda.Event()
        done.record(X)
        cur.wait_event(done)
        src = _source(me, step, W)
        block = st.g[me][_slot(src, S, K)].view(S, K)
        out[src * S : (src + 1) * S].copy_(linear.quant_method.apply(linear, block, None))
    return out
def matmul_reduce_scatter(group, x: torch.Tensor, linear, st=None) -> torch.Tensor:
    if opf_rows(x, linear):
        return _full_oproj(x, linear)
    if _pull3():
        return _matmul_reduce_scatter_pull3(x, linear, st or _state)
    return torch.ops.symm_mem.fused_matmul_reduce_scatter(
        x.contiguous(), linear.weight.t(), "sum", scatter_dim=0, group_name=group.device_group.group_name
    )
def _matmul_reduce_scatter_pull3(x: torch.Tensor, linear, st) -> torch.Tensor:
    """Torch's pull scheme with three buffers and flags between pairs of ranks.
    Bit-equal to torch's op: the same mm.out GEMMs on the same rows, the same [W, S, N] slots, torch's own ``reduce_partials``
    (fp32 sum in slot order)."""
    W, me, N, hdl = st.world, st.rank, linear.weight.shape[0], st.hdl
    S = x.shape[0] // W
    x, wt = x.contiguous(), linear.weight.t()
    cur = torch.cuda.current_stream()
    P, Q, F = st.rs_streams
    for s_ in (P, Q, F):
        s_.wait_stream(cur)
    stacked = torch.empty((W * S, N), dtype=x.dtype, device=x.device)
    span = st.rows * st.hidden
    def buf(rank: int, b: int) -> torch.Tensor:
        return st.r[rank][b * span : b * span + S * N].view(S, N)
    with torch.cuda.stream(P):
        _run(lambda: hdl.barrier(channel=CH_RS_ENTRY))
    for s in range(1, W):
        dest, src, b = (me + s) % W, (me - s) % W, s % NBUF
        if s > NBUF:
            _run(lambda d=(me + s - NBUF) % W: hdl.wait_signal(d, channel=CH_RS_FREE))
        _run(lambda d=dest, o=buf(me, b): torch.mm(x[d * S : (d + 1) * S], wt, out=o))
        _run(lambda d=dest: hdl.put_signal(d, channel=CH_RS_READY))
        with torch.cuda.stream(Q):
            _run(lambda r=src: hdl.wait_signal(r, channel=CH_RS_READY))
            ready = torch.cuda.Event()
            ready.record(Q)
        P.wait_event(ready)
        with torch.cuda.stream(P):
            _run(lambda r=src, i=buf(src, b): stacked[r * S : (r + 1) * S].copy_(i))
            pulled = torch.cuda.Event()
            pulled.record(P)
        F.wait_event(pulled)
        with torch.cuda.stream(F):
            _run(lambda r=src: hdl.put_signal(r, channel=CH_RS_FREE))
    _run(lambda: torch.mm(x[me * S : (me + 1) * S], wt, out=stacked[me * S : (me + 1) * S]))
    with torch.cuda.stream(F):
        for s in range(max(1, W - NBUF), W):
            _run(lambda d=(me + s) % W: hdl.wait_signal(d, channel=CH_RS_FREE))
    cur.wait_stream(P)
    out = _reduce(stacked.view(W, S, N))
    cur.wait_stream(F)
    cur.wait_stream(Q)
    return out
_opf = None
OPF_MIN_TOKENS = int(os.environ.get("MSOKC_OPF_MIN", "2304"))
def opf_rows(x: torch.Tensor, linear) -> bool:
    T = x.shape[0]
    return _opf is not None and getattr(linear, "opf", None) is not None and OPF_MIN_TOKENS <= T and T % WORLD == 0 and 2 * x.numel() <= _opf[1][0].numel()
def opf_setup(group, attns) -> int:
    global _opf
    if _opf is not None or os.environ.get("MSOKC_OPF", "1") == "0" or group.world_size != WORLD or not attns:
        return 0
    lins = [attns[k].o_proj for k in sorted(attns)]
    N, K = lins[0].weight.shape
    n_buf = 2 * WORLD * (CE_MAX_TOKENS // WORLD) * K
    n = int((float(os.environ.get("MSOKC_OPF_GIB", "7.6")) * 2**30 - 2 * n_buf) // (2 * N * K * WORLD))
    n = min(n, len(lins) - 1) // 2 * 2
    ok = n > 0 and _pull3() and all(linear_supported(lin) and tuple(lin.weight.shape) == (N, K) for lin in lins[:n])
    buf, st = None, None
    if _agreed(group, ok):
        from torch.distributed import _symmetric_memory as symm_mem
        try:
            buf = symm_mem.empty(n_buf, dtype=torch.bfloat16, device=lins[0].weight.device)
        except Exception as e:
            logger.warning("MSOKC_OPF: alloc: %s", e)
        if _agreed(group, buf is not None):
            try:
                hdl = symm_mem.rendezvous(buf, group.device_group.group_name)
                assert hdl.rank == group.rank_in_group and hdl.world_size == WORLD
                st = (hdl, [hdl.get_buffer(p, (n_buf,), torch.bfloat16, 0) for p in range(WORLD)])
            except Exception as e:
                logger.warning("MSOKC_OPF: rendezvous: %s", e)
    if not _agreed(group, st is not None):
        return 0
    for i, lin in enumerate(lins[:n]):
        w = lin.weight
        g = torch.empty((WORLD, N, K), dtype=w.dtype, device=w.device)
        torch.distributed.all_gather_into_tensor(g, w.contiguous(), group=group.device_group)
        full = torch.empty((N, WORLD * K), dtype=w.dtype, device=w.device)
        full.view(N, WORLD, K).copy_(g.permute(1, 0, 2))
        lin.opf = (full, i % 2)
        del g
    torch.cuda.empty_cache()
    _opf = st
    logger.info("MSOKC_OPF: whole o_proj on layers %d-%d of %d, %.2f GiB", min(attns), sorted(attns)[n - 1], len(lins), n * N * K * 16 / 2**30)
    return n
def _gemm(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    m = torch.backends.cuda.matmul
    keep, m.allow_bf16_reduced_precision_reduction = m.allow_bf16_reduced_precision_reduction, False
    try:
        return bf16_gemm_dispatch(a, w, None)
    finally:
        m.allow_bf16_reduced_precision_reduction = keep
_OPF_LOGGED = []
def _full_oproj(x: torch.Tensor, linear) -> torch.Tensor:
    """Patch OPF: my rows, one GEMM of my rows of every rank's x by the whole weight (fp32 sum, one rounding). Buffer b is layer parity: I rewrite it two calls on, after the waits of the call between, so no free flag is needed. Each parity's region starts at a fixed offset, whatever the rows."""
    hdl, bufs = _opf
    w, b = linear.opf
    W, me = hdl.world_size, hdl.rank
    S, K = x.shape[0] // W, x.shape[1]
    n, x = bufs[me].numel() // 2, x.contiguous()
    if (x.shape[0] < CE_MAX_TOKENS) not in _OPF_LOGGED and me == 0:
        _OPF_LOGGED.append(x.shape[0] < CE_MAX_TOKENS)
        logger.info("MSOKC_OPF: block ran, %d rows", x.shape[0])
    _run(lambda: bufs[me][b * n:b * n + x.numel()].copy_(x.view(-1)))
    for s in range(1, W):
        _run(lambda d=(me + s) % W: hdl.put_signal(d, channel=0))
    a = torch.empty((S, W * K), dtype=x.dtype, device=x.device)
    _run(lambda: a[:, me * K:(me + 1) * K].copy_(x[me * S:(me + 1) * S]))
    for s in range(1, W):
        r = (me - s) % W
        _run(lambda r=r: hdl.wait_signal(r, channel=0))
        _run(lambda r=r: a[:, r * K:(r + 1) * K].copy_(bufs[r][b * n + me * S * K:b * n + (me + 1) * S * K].view(S, K)))
    return _gemm(a, w)
