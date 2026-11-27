import logging
import torch
from sglang.kernels.ops.communication import muse_spark_all_gather_norm_residual as boundary_kernel
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import fused_norm_residual
from sglang.srt.layers.muse_spark_opt import gather_proj
from sglang.srt.layers.muse_spark_opt.component import Component, check_close, run_phases
logger = logging.getLogger(__name__)
ENABLED = False
SM90_CLUSTERS = False
_HIDDEN = 8192
_SELF_TEST_ROWS = (1, 8, 16, 24, 32, 33, 128, 192, 512)
_WORLD_SIZES = (4, 8)
_reported = set()
_allowance_set = False
def _build():
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("meant for (9, 0); other parts keep stock's own gate")
    comm = gather_proj.tp_comm()
    if comm is None or comm.disabled or not comm.has_multicast or comm.world_size not in _WORLD_SIZES:
        raise RuntimeError("needs a multicast CustomAllReduceV2 on 4 or 8 ranks")
    global _allowance_set
    boundary_kernel.allow_sm90_boundary(True, clusters=SM90_CLUSTERS)
    _allowance_set = True
    return boundary_kernel.all_gather_norm_residual
def _self_test(run, **_) -> None:
    comm = gather_proj.tp_comm()
    def prepare():
        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=device)
        gen.manual_seed(41)
        n_local = _HIDDEN // comm.world_size
        post_weight = (1.0 + 0.1 * torch.randn(_HIDDEN, generator=gen, device=device)).to(torch.bfloat16)
        pre_weight = (1.0 + 0.1 * torch.randn(_HIDDEN, generator=gen, device=device)).to(torch.bfloat16)
        alpha = 0.5 + 0.1 * torch.rand(_HIDDEN, generator=gen, device=device)
        beta = 0.5 + 0.1 * torch.rand(_HIDDEN, generator=gen, device=device)
        kwargs = dict(post_norm_is_input_scale=True, post_weight=post_weight, pre_weight=pre_weight, alpha=alpha, beta=beta)
        cases = []
        for rows in _SELF_TEST_ROWS:
            if not boundary_kernel.all_gather_norm_residual_supported(comm, rows, _HIDDEN):
                if rows <= 8:
                    raise AssertionError(f"all_gather_norm_residual_supported declines {rows} rows")
                continue
            branch = torch.randn(rows, _HIDDEN, generator=gen, device=device).to(torch.bfloat16)
            stream = torch.randn(rows, _HIDDEN, generator=gen, device=device)
            local = branch[:, comm.rank * n_local : (comm.rank + 1) * n_local].contiguous()
            want_output, want_stream, _ = fused_norm_residual(branch, stream, 1e-6, 1e-6, cluster_size=1, **kwargs)
            cases.append((rows, local, stream, want_output, want_stream))
        _load_kernels(comm, [case[0] for case in cases])
        return cases, kwargs
    def collectives(state):
        cases, kwargs = state
        return [run(comm, local, stream, 1e-6, 1e-6, **kwargs) for _, local, stream, _, _ in cases]
    def compare(state, gots):
        for (rows, _, _, want_output, want_stream), (got_output, got_stream) in zip(state[0], gots):
            check_close(got_output, want_output, tol=5e-3, what=f"gather_boundary output, {rows} rows")
            check_close(got_stream, want_stream, tol=5e-3, what=f"gather_boundary stream, {rows} rows")
    run_phases(prepare=prepare, collectives=collectives, compare=compare)
def _load_kernels(comm, row_counts) -> None:
    for rows in row_counts:
        config = boundary_kernel._boundary_config(_HIDDEN, rows, comm.config.num_push_blocks)
        boundary_kernel._jit_module(_HIDDEN, comm.world_size, config, True, True, True)
COMPONENT = Component(name="gather_boundary", enabled=ENABLED, build=_build, self_test=_self_test, rank_local_fallback=False, collective_self_test=True)
def load() -> None:
    COMPONENT.load()
    if _allowance_set and not COMPONENT.active:
        boundary_kernel.allow_sm90_boundary(False)
def report_use(*, comm, rows: int, deferred: bool) -> None:
    if not COMPONENT.active or comm is None or comm.rank != 0 or (rows, deferred) in _reported:
        return
    _reported.add((rows, deferred))
    logger.info("muse_spark_opt gather_boundary use: m=%d path=%s", rows, "boundary" if deferred else "separate_gather")
