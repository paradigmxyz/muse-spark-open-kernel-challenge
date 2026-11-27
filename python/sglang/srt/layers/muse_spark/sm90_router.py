"""Muse Spark router GEMMs (FP32 logits over 256 experts) on sm_90.

T <= 8 uses stock's FP32 router kernel on a hidden-major weight; 9 <= T <= 256 runs
the bf16 hi/lo split in one wgmma kernel. Larger batches keep stock's path."""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

MAX_TOKENS = 8

_router_gemm = None
_split2 = None


def _swapped(w: torch.Tensor) -> bool:
    return w.dim() == 2 and w.t().is_contiguous()


def _fits(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and w.is_cuda
        and x.device == w.device
        and x.dtype == torch.float32
        and w.dtype == torch.float32
        and x.dim() == 2
        and w.dim() == 2
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == w.shape[1]
        and x.is_contiguous()
        and w.shape[0] % _router_gemm._N_TILE == 0
        and w.shape[1]
        % (_router_gemm._SPLIT_K * _router_gemm._THREADS // (_router_gemm._N_TILE // 4))
        == 0
    )


def _ws(n: int, device: torch.device) -> torch.Tensor:
    return torch.zeros(
        _router_gemm._SPLIT_K * MAX_TOKENS * n + n // _router_gemm._N_TILE,
        dtype=torch.float32,
        device=device,
    )


def _gemm(x: torch.Tensor, w_kn: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.shape[0], w_kn.shape[1]), dtype=torch.float32, device=x.device)
    _router_gemm._jit_module(MAX_TOKENS, w_kn.shape[0]).run(x, w_kn, out, ws)
    return out


def setup() -> None:
    global _router_gemm
    if not torch.cuda.is_available():
        raise RuntimeError("muse_spark sm90 router: no CUDA")
    from sglang.kernels.ops.gemm import muse_spark_router_gemm as router_gemm

    _router_gemm = router_gemm
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device="cpu").manual_seed(1234)
    w = (torch.randn(256, 8192, generator=g, dtype=torch.float32) * 0.02).to(dev)
    w_kn = w.t().contiguous()
    ws = _ws(256, dev)
    for t in range(1, MAX_TOKENS + 1):
        x = (
            torch.randn(t, 8192, generator=g, dtype=torch.float32)
            .to(torch.bfloat16)
            .float()
            .to(dev)
        )
        if not _fits(x, w_kn.t()):
            raise RuntimeError("muse_spark sm90 router self-test: shape not supported")
        ref = x.double() @ w.double().t()
        a = _gemm(x, w_kn, ws)
        b = _gemm(x, w_kn, ws)
        torch.cuda.synchronize()
        if not torch.equal(a, b):
            raise RuntimeError(
                f"muse_spark sm90 router self-test: not deterministic at T={t}"
            )
        err = (a.double() - ref).abs().max().item()
        if not err <= 2e-6 * max(ref.abs().max().item(), 1.0):
            raise RuntimeError(
                f"muse_spark sm90 router self-test: T={t} max err {err:.3e}"
            )
    if float(ws[-(256 // _router_gemm._N_TILE) :].abs().sum().item()) != 0.0:
        raise RuntimeError("muse_spark sm90 router self-test: counters not reset")
    # Optional backend probe: any failure leaves the stock split2 path.
    try:
        _split2_setup(dev)
        logger.info("muse_spark sm90 router GEMM: self-test ok (T 1..256)")
    except Exception as exc:
        logger.warning("muse_spark sm90 router GEMM disabled: %s", exc)


def _split2_setup(dev: torch.device) -> None:
    global _split2
    from sglang.kernels.ops.gemm import muse_spark_router_sm90

    ext = muse_spark_router_sm90.build()
    g = torch.Generator(device="cpu").manual_seed(4321)
    w = (torch.randn(256, 8192, generator=g, dtype=torch.float32) * 0.045).to(dev)
    packed = muse_spark_router_sm90.pack(w)
    for t in (1, 8, 9, 16, 24, 32, 40, 64, 128, 200, 256):
        x = (
            torch.randn(t, 8192, generator=g, dtype=torch.float32)
            .to(dev)
            .to(torch.bfloat16)
        )
        ref = x.double() @ w.double().t()
        a = muse_spark_router_sm90.run(ext, x, packed)
        b = muse_spark_router_sm90.run(ext, x, packed)
        torch.cuda.synchronize()
        if not torch.equal(a, b):
            raise RuntimeError(
                f"muse_spark sm90 router GEMM self-test: not deterministic at T={t}"
            )
        err = float((a.double() - ref).norm() / ref.norm())
        if not err <= 2e-5:
            raise RuntimeError(
                f"muse_spark sm90 router GEMM self-test: T={t} rel err {err:.3e}"
            )
    _split2 = (muse_spark_router_sm90, ext)


def supports(router: Any, hidden_states: torch.Tensor, *, split2: bool) -> bool:
    if split2:
        x = hidden_states
        return (
            _split2 is not None
            and router._sm90_router_packed is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and 1 <= x.shape[0] <= _split2[0].MAX_TOKENS
            and x.shape[1] == 8192
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
            and x.device == router._sm90_router_packed.device
        )
    if _router_gemm is None:
        return False
    w = router.weight
    if not _fits(hidden_states, w):
        return False
    return _swapped(w) and router._sm90_router_ws is not None


def prepare_router(router: Any) -> None:
    w = router.weight
    if w.dtype != torch.float32 or not w.is_cuda or w.dim() != 2:
        return
    if w.shape[0] % _router_gemm._N_TILE or w.shape[1] % (
        _router_gemm._SPLIT_K * _router_gemm._THREADS // (_router_gemm._N_TILE // 4)
    ):
        return
    if _split2 is not None and tuple(w.shape) == (256, 8192):
        router._sm90_router_packed = _split2[0].pack(w)
    if not _swapped(w):
        router.weight.data = w.data.t().contiguous().t()
    router._sm90_router_ws = _ws(w.shape[0], w.device)


def run(
    router: Any, hidden_states: torch.Tensor, *, split2: bool
) -> Optional[torch.Tensor]:
    if split2:
        return _split2[0].run(_split2[1], hidden_states, router._sm90_router_packed)
    return _gemm(hidden_states, router.weight.t(), router._sm90_router_ws)
