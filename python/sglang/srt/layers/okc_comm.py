"""Fused GEMM + collective for Muse's sequence-parallel prefill on Hopper (Open Kernel Challenge).

SGLang's SP hooks (layers/layernorm_sp.py) can run qkv's all-gather + GEMM and o_proj's GEMM + reduce-scatter as torch
symmetric-memory fused ops, written for Blackwell. decide() runs once at model construction on every TP rank: it sizes
the workspace for the largest prefill bucket, checks both ops against the unfused result (eager and under CUDA-graph
capture), times them against NCCL + cuBLAS, and enables only what works and wins on every rank (else stock SP)."""
import logging
import os

import torch
import torch.nn.functional as F

try:
    import torch.distributed._symmetric_memory  # noqa: F401  (registers torch.ops.symm_mem)
except Exception:  # noqa: BLE001  (decide() then reports the fused ops as unavailable)
    pass

logger = logging.getLogger("sglang.okc_comm")

MAX_TOKENS = int(os.environ.get("SGLANG_OKC_COMM_MAX_TOKENS", "16384"))  # largest prefill bucket (tokens)
MIN_GAIN = float(os.environ.get("SGLANG_OKC_COMM_MIN_GAIN", "0.03"))  # fused must be this much faster
_RETURN_A = [True]  # fused_all_gather_matmul(return_A=False) skips materializing the gathered input (torch >= 2.6)


def ag_matmul(a_shard, weight, group_name):
    """all_gather(a_shard, dim 0) @ weight.T as one pipelined fused op: [world * rows, N]."""
    kw = {} if _RETURN_A[0] else {"return_A": False}
    _, outs = torch.ops.symm_mem.fused_all_gather_matmul(
        a_shard, [weight.t()], gather_dim=0, group_name=group_name, **kw
    )
    return outs[0]


def matmul_rs(x, weight, group_name):
    """reduce_scatter(x @ weight.T, sum, dim 0) as one pipelined fused op: [rows / world, N]."""
    return torch.ops.symm_mem.fused_matmul_reduce_scatter(
        x, weight.t(), "sum", scatter_dim=0, group_name=group_name
    )


def _rnd(shape, seed, scale=1.0):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    return (torch.randn(shape, generator=g, device="cuda", dtype=torch.float32) * scale).to(torch.bfloat16)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9)).item()


def _time(fn, reps=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1))
    return best


def _captured_equal(fn, ref, tol):
    """fn under CUDA-graph capture + replay reproduces ref (the eager result)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        out = fn()
    g.replay()
    torch.cuda.synchronize()
    return _rel(out, ref) <= tol


def _agree(group, ok):
    """True on every rank iff ok on every rank (a collective: every rank calls it at the same point)."""
    t = group.all_reduce(torch.tensor([1.0 if ok else 0.0], dtype=torch.float32, device="cuda"))
    return float(t.item()) == group.world_size


def _local(fn):
    """fn() -> bool, with a rank-local exception counted as False (the caller votes before branching)."""
    try:
        return bool(fn())
    except Exception as e:  # noqa: BLE001
        logger.warning("okc_comm: rank-local failure %r", e)
        return False


def _measure(group, col_shape, row_shape, max_tokens):
    """Every branch below follows an _agree() vote, so all ranks run the same sequence of collectives: a check that
    fails on one rank turns the op off everywhere instead of leaving the other ranks waiting in a collective."""
    world, rank = group.world_size, group.rank_in_group
    name = group.device_group.group_name
    n_col, k_col = col_shape  # qkv weight [N, K]
    n_row, k_row = row_shape  # o_proj weight [N, K]
    rows = -(-max_tokens // world)
    out = [0.0] * 6  # ok_ag, ok_rs, t_ag_fused, t_ag_nccl, t_rs_fused, t_rs_nccl
    have = _local(lambda: hasattr(torch.ops.symm_mem, "fused_all_gather_matmul")
                  and hasattr(torch.ops.symm_mem, "fused_matmul_reduce_scatter"))
    if not _agree(group, have):
        return out

    def workspace():
        from torch.distributed._symmetric_memory import get_symm_mem_workspace

        # never grows during CUDA-graph capture: size it for the largest op here, outside any capture
        get_symm_mem_workspace(name, min_size=int(1.25 * max(rows * k_col * 2, rows * n_row * 4)))
        return True

    if not _agree(group, _local(workspace)):
        return out
    small = 64
    # ---- all-gather + GEMM: eager correctness (return_A=False where this torch has it), then capture
    a = _rnd((small, k_col), 1000 + rank)
    w = _rnd((n_col, k_col), 7, 0.02)
    full = a.new_empty((world * small, k_col))
    group.all_gather_into_tensor(full, a)
    ref = F.linear(full, w)
    _RETURN_A[0] = False
    got = [None]

    def ag_eager():
        got[0] = ag_matmul(a, w, name)
        return _rel(got[0], ref) < 2e-2

    ok_ag = _agree(group, _local(ag_eager))
    if not ok_ag:
        _RETURN_A[0] = True
        ok_ag = _agree(group, _local(ag_eager))
    if ok_ag:
        ok_ag = _agree(group, _local(lambda: _captured_equal(lambda: ag_matmul(a, w, name), got[0], 1e-3)))
    # ---- GEMM + reduce-scatter
    x = _rnd((world * small, k_row), 2000 + rank)
    w2 = _rnd((n_row, k_row), 8, 0.02)
    full2 = F.linear(x, w2)
    ref2 = full2.new_empty((small, n_row))
    group.reduce_scatter_tensor(ref2, full2)
    got2 = [None]

    def rs_eager():
        got2[0] = matmul_rs(x, w2, name)
        return _rel(got2[0], ref2) < 3e-2

    ok_rs = _agree(group, _local(rs_eager))
    if ok_rs:
        ok_rs = _agree(group, _local(lambda: _captured_equal(lambda: matmul_rs(x, w2, name), got2[0], 1e-3)))
    out[0], out[1] = float(ok_ag), float(ok_rs)
    # ---- timing at the largest prefill bucket (every rank runs the same sequence; collectives have no local branch)
    if ok_ag:
        a = _rnd((rows, k_col), 3000 + rank)
        gathered = a.new_empty((world * rows, k_col))

        def nccl_ag():
            group.all_gather_into_tensor(gathered, a)
            return F.linear(gathered, w)

        out[2], out[3] = _time(lambda: ag_matmul(a, w, name)), _time(nccl_ag)
    if ok_rs:
        x = _rnd((world * rows, k_row), 4000 + rank)
        scattered = x.new_empty((rows, n_row))

        def nccl_rs():
            group.reduce_scatter_tensor(scattered, F.linear(x, w2))
            return scattered

        out[4], out[5] = _time(lambda: matmul_rs(x, w2, name)), _time(nccl_rs)
    return out


def decide(group, col_shape, row_shape, max_tokens=None):
    """(fused all-gather+GEMM, fused GEMM+reduce-scatter) for the SP participant linears; the same on every rank.
    SGLANG_OKC_SP_FUSED: 0 (default until it has run on 8 GPUs) = never, 1 = both without the timing comparison,
    auto = measured."""
    mode = os.environ.get("SGLANG_OKC_SP_FUSED", "auto")
    if mode == "0":
        return False, False
    world = group.world_size
    res = [0.0] * 6
    try:
        res = _measure(group, col_shape, row_shape, max_tokens or MAX_TOKENS)
    except Exception as e:  # noqa: BLE001
        logger.warning("okc_comm: fused collectives off on this rank (%r)", e)
    total = group.all_reduce(torch.tensor(res, dtype=torch.float32, device="cuda"))  # sum over ranks
    s = [float(v) for v in total.tolist()]
    ok_ag, ok_rs = s[0] == world, s[1] == world
    t_af, t_an, t_rf, t_rn = (v / world for v in s[2:])  # mean over ranks (ms)
    use_ag = ok_ag and (mode == "1" or t_af < (1.0 - MIN_GAIN) * t_an)
    use_rs = ok_rs and (mode == "1" or t_rf < (1.0 - MIN_GAIN) * t_rn)
    logger.warning(
        "okc_comm: all-gather+GEMM %s (works on %d/%d ranks, fused %.2f ms vs NCCL+cuBLAS %.2f ms), "
        "GEMM+reduce-scatter %s (works on %d/%d ranks, fused %.2f ms vs %.2f ms), return_A=%s",
        "FUSED" if use_ag else "unfused", int(s[0]), world, t_af, t_an,
        "FUSED" if use_rs else "unfused", int(s[1]), world, t_rf, t_rn, _RETURN_A[0],
    )
    return use_ag, use_rs
