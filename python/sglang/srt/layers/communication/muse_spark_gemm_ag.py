"""Column-parallel bf16 GEMM + all-gather for a replicated projection at decode M.

``out = x @ weight.T (+ b) (+ c)`` where ``x`` is identical on every TP rank
(e.g. an all-reduced tensor) and every rank needs the full result. Each rank
runs the bf16 GEMM dispatcher on its contiguous ``N / world`` row block of the
weight (reading ``1 / world`` of the bytes), then one kernel multicast-stores the
slice into every peer's CustomAllReduceV2 push workspace and Lamport-spins the
full rows together. Any TP world size; needs the plane's multicast mapping.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    all_gather,
    gemm_ag_supported,
    projection_max_tokens,
)

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )


def reserve_projection_workspace(comm: Optional[CustomAllReduceV2], n: int) -> None:
    """Reserve shared push storage during model construction, before capture.

    Keep the all-reduce thresholds and counter/launch geometry unchanged.
    The gather strides over its output using the existing counter capacity.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    active = (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size in (4, 8)
        and n in (4096, 8192)
    )
    if active:
        comm.reserve_push_capacity(
            max(projection_max_tokens(w) * w * 2 for w in (4096, 8192) if w <= n)
        )
    multicast = isinstance(comm, CustomAllReduceV2) and comm.has_multicast
    _log_projection_sharding_once(active=active, multicast=multicast)
_projection_sharding_logged = False
def _log_projection_sharding_once(active: bool, multicast: bool) -> None:
    global _projection_sharding_logged
    if _projection_sharding_logged:
        return
    _projection_sharding_logged = True
    logging.getLogger(__name__).info(
        "Muse pre/post-expert projections: gemm_ag TP sharding %s (M up to %d, multicast=%s)",
        "active" if active else "OFF, replicated fallback",
        MAX_TOKENS,
        multicast,
    )


def gemm_local(
    comm: CustomAllReduceV2, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """This rank's ``[M, N / world]`` column slice of ``x @ weight.T``."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_local = weight.shape[0] // comm.world_size
    w_slice = weight[comm.rank * n_local : (comm.rank + 1) * n_local]
    return bf16_gemm_dispatch(x.contiguous(), w_slice, None)


def gemm_ag(
    comm: CustomAllReduceV2,
    x: torch.Tensor,
    weight: torch.Tensor,
    b: Optional[torch.Tensor] = None,
    c: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``x @ weight.T (+ b) (+ c)``; ``weight`` is the FULL replicated [N, K]."""
    local = gemm_local(comm, x, weight)
    if out is None:
        out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    return all_gather(comm, local, out, b, c)
_xray_gemm_ag = "OFF"
def _record_xray() -> None:
    from sglang.srt.layers.muse_spark.muse_spark_xray import record
    record("gemm_ag", _xray_gemm_ag)
SELF_TEST_TOKENS = (8, 16, 32, 64, 128, 256, MAX_TOKENS, 768, 1024)
def self_test_large_m(comm: Optional[CustomAllReduceV2], weights) -> bool:
    from sglang.kernels.ops.communication.muse_spark_all_gather import (
        disable_large_m_projection,
        disable_pooler_extension,
    )
    from sglang.srt.layers.communication.muse_spark_collectives import tp_vote
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    log = logging.getLogger(__name__)
    device = weights[0].device
    bad = [0, 0]
    probe = torch.empty(1, 1, dtype=weights[0].dtype, device=device)
    cases = [
        (weight, m)
        for weight in weights
        for m in SELF_TEST_TOKENS
        if gemm_ag_supported(comm, probe.to(weight.dtype).expand(m, weight.shape[1]), weight, num_requests=1)
    ]
    if not cases:
        bad = [1, 1]
        log.info("Muse gemm_ag large-M self-test: no supported shape")
    inputs, refs = [None] * len(cases), [None] * len(cases)
    gen = torch.Generator(device=device).manual_seed(0)
    for i, (weight, m) in enumerate(cases):
        try:
            n, k = weight.shape
            rows = n // comm.world_size
            inputs[i] = torch.randn(m, k, generator=gen, device=device).to(weight.dtype)
            refs[i] = torch.cat(
                [bf16_gemm_dispatch(inputs[i], weight[r * rows : (r + 1) * rows], None) for r in range(comm.world_size)],
                dim=1,
            )
        except Exception as e:  # noqa: BLE001 - local only: this rank still issues every gemm_ag below, then votes fail
            bad[int(m > MAX_TOKENS)] = 1
            log.warning("Muse gemm_ag large-M self-test reference step raised (m=%d): %s", m, e)
    outs = []
    for i, (weight, m) in enumerate(cases):
        x = inputs[i] if inputs[i] is not None else torch.zeros(m, weight.shape[1], dtype=weight.dtype, device=device)
        log.info("Muse gemm_ag large-M self-test running (m=%d, n=%d, k=%d)", m, weight.shape[0], weight.shape[1])
        outs.append(gemm_ag(comm, x, weight))
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for (weight, m), out, ref in zip(cases, outs, refs):
            if ref is not None and not torch.equal(out, ref):
                bad[int(m > MAX_TOKENS)] = 1
                log.warning(
                    "Muse gemm_ag large-M self-test mismatch (m=%d, n=%d): %d of %d outputs differ",
                    m, weight.shape[0], int((out != ref).sum()), out.numel(),
                )
    except Exception as e:  # noqa: BLE001 - any failure votes the feature off
        bad = [1, 1]
        log.warning("Muse gemm_ag large-M self-test comparison raised: %s", e)
    del inputs, refs, outs
    fail = tp_vote(bad)
    passed = fail[0] == 0
    if not passed:
        disable_large_m_projection()
    elif fail[1]:
        disable_pooler_extension()
    log.info("Muse gemm_ag large-M self-test %s", "PASS" if passed and not fail[1] else
             "FAIL above MAX_TOKENS, pooler capped at MAX_TOKENS" if passed else "FAIL, large-M sharding disabled on all ranks")
    global _xray_gemm_ag
    _xray_gemm_ag = ("large-M on" if not fail[1] else f"large-M on, pooler <= {MAX_TOKENS}") if passed else "OFF"
    _record_xray()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return passed
