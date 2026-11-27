import logging
import torch
from sglang.kernels.ops.communication.muse_spark_all_gather import MAX_TOKENS, _jit_module, gemm_ag_supported
from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_ag
from sglang.srt.layers.muse_spark_opt.component import Component, check_close, run_phases
logger = logging.getLogger(__name__)
ENABLED = False
SM90_MIN_TOKENS = 9
SM90_MAX_TOKENS = 512
SM90_POOLER_SMALL_M = False
_SELF_TEST_SHAPES = (
    (8, 4096, 8192),
    (9, 4096, 8192),
    (33, 8192, 4096),
    (160, 4096, 8192),
    (512, 8192, 4096),
    (512, 4096, 8192),
    (1024, 8192, 4096),
    (1024, 4096, 8192),
    (2048, 8192, 4096),
)
_WORLD_SIZES = (4, 8)
_reported = set()
def tp_comm():
    from sglang.srt.distributed import get_tp_group
    return get_tp_group().ca_comm
def reserves_push_workspace() -> bool:
    capability = torch.cuda.get_device_capability()
    return capability == (10, 3) or (ENABLED and capability == (9, 0))
def reserved_rows() -> int:
    capability = torch.cuda.get_device_capability()
    return SM90_MAX_TOKENS if ENABLED and capability == (9, 0) else MAX_TOKENS
def _report_use(site: str, comm, rows: int, taken: bool) -> None:
    if not COMPONENT.active or comm is None or comm.rank != 0 or (site, rows, taken) in _reported:
        return
    _reported.add((site, rows, taken))
    logger.info("muse_spark_opt gather_proj use: site=%s m=%d path=%s", site, rows, "gemm_ag" if taken else "replicated")
def supported(*, comm, x: torch.Tensor, weight: torch.Tensor, site: str) -> bool:
    if COMPONENT.active and x.shape[0] >= SM90_MIN_TOKENS:
        taken = gemm_ag_supported(comm, x, weight, sm90_max_tokens=SM90_MAX_TOKENS)
    else:
        taken = gemm_ag_supported(comm, x, weight)
    _report_use(site, comm, x.shape[0], taken)
    return taken
def pre_expert_supported(*, comm, x: torch.Tensor, weight: torch.Tensor) -> bool:
    if torch.cuda.get_device_capability(x.device) == (10, 3):
        return gemm_ag_supported(comm, x, weight)
    rows_ok = x.shape[0] >= SM90_MIN_TOKENS or SM90_POOLER_SMALL_M
    taken = COMPONENT.active and rows_ok and gemm_ag_supported(comm, x, weight, sm90_max_tokens=SM90_MAX_TOKENS)
    _report_use("pre_expert", comm, x.shape[0], taken)
    return taken
def _build():
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("meant for (9, 0); other parts keep stock's own rule")
    comm = tp_comm()
    if comm is None or comm.disabled or not comm.has_multicast or comm.world_size not in _WORLD_SIZES:
        raise RuntimeError("needs a multicast CustomAllReduceV2 on 4 or 8 ranks")
    from sglang.kernels.ops.communication.muse_spark_all_gather import push_capacity
    if push_capacity(comm) < SM90_MAX_TOKENS * 8192 * 2:
        raise RuntimeError(f"push workspace of {push_capacity(comm)} bytes is below {SM90_MAX_TOKENS} rows of 8192 (not reserved)")
    return gemm_ag
def _self_test(run, **_) -> None:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    comm = tp_comm()
    def prepare():
        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=device)
        gen.manual_seed(31)
        cases = []
        for rows, n, k in _SELF_TEST_SHAPES:
            if rows > SM90_MAX_TOKENS:
                continue
            x = torch.randn(rows, k, generator=gen, device=device).to(torch.bfloat16)
            weight = (torch.randn(n, k, generator=gen, device=device) * 0.02).to(torch.bfloat16)
            if not gemm_ag_supported(comm, x, weight, sm90_max_tokens=SM90_MAX_TOKENS):
                raise AssertionError(f"gemm_ag_supported declines {rows} x {k} -> {n}")
            cases.append((rows, n, k, x, weight, bf16_gemm_dispatch(x, weight, None), torch.empty(rows, n, dtype=torch.bfloat16, device=device)))
        _load_kernels(comm, sorted({case[1] for case in cases}))
        return cases
    def collectives(cases):
        for _, _, _, x, weight, _, out in cases:
            run(comm, x, weight, out=out)
    def compare(cases, _):
        for rows, n, k, _, _, want, got in cases:
            check_close(got, want, tol=1e-2, what=f"gather_proj {rows} x {k} -> {n}")
    run_phases(prepare=prepare, collectives=collectives, compare=compare)
def _load_kernels(comm, widths) -> None:
    for n in widths:
        _jit_module(n, comm.world_size)
COMPONENT = Component(name="gather_proj", enabled=ENABLED, build=_build, self_test=_self_test, rank_local_fallback=False, collective_self_test=True)
