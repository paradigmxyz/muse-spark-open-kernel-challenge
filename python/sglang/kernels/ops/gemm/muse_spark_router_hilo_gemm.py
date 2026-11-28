"""MoE router GEMM with FP32 accumulation: BF16 hi/lo weight split on wgmma, or plain FP32."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

FP32_MAX_TOKENS = 8
_SPLITS = (1, 2, 4, 8)
_checked = {}  # (weight shape, device) -> (hilo ok, fp32 ok)
_prepared = {}  # router weight -> (packed hi/lo weight or None, fp32 ok)


@cache_once
def _jit_module():
    return load_jit(
        "muse_spark_router_hilo_gemm",
        cuda_files=["muse_spark/router_hilo_gemm.cuh"],
        cuda_wrappers=[
            ("run_hilo", "MuseSparkRouterHiloGemm::run_hilo"),
            ("run_fp32", "MuseSparkRouterHiloGemm::run_fp32"),
        ],
    )


@cache_once
def _sm_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def hilo_launch_config(num_tokens, num_experts, sm_count):
    tok_tile = 64 if num_tokens <= 64 else 128
    blocks = (2 * num_experts // 64) * (-(-num_tokens // tok_tile))
    return tok_tile, next((s for s in _SPLITS if blocks * s >= sm_count), _SPLITS[-1])


def _rows_supported(x, dtype):
    return (
        x.dim() == 2
        and x.dtype == dtype
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )


def _hilo_gemm(x, w_hilo, num_tokens=None, config=None):
    num_experts = w_hilo.shape[0] // 2
    tok_tile, split = config or hilo_launch_config(
        num_tokens or x.shape[0], num_experts, _sm_count(x.device)
    )
    out = torch.empty(x.shape[0], num_experts, dtype=torch.float32, device=x.device)
    _jit_module().run_hilo(x, w_hilo, out, tok_tile, split)
    return out


def _fp32_gemm(x, weight):
    out = torch.empty(x.shape[0], weight.shape[0], dtype=torch.float32, device=x.device)
    _jit_module().run_fp32(x, weight, out)
    return out


def router_hilo_gemm(x, weight, num_tokens=None):
    """A shard launches as the whole num_tokens batch would."""
    w_hilo = _prepared.get(weight, (None,))[0]
    if w_hilo is not None and _rows_supported(x, torch.bfloat16):
        return _hilo_gemm(x, w_hilo, num_tokens)


def router_fp32_gemm(x, weight):
    ok = _prepared.get(weight, (None, False))[1]
    if ok and _rows_supported(x, torch.float32) and 1 <= x.shape[0] <= FP32_MAX_TOKENS:
        return _fp32_gemm(x, weight)


@torch.no_grad()
def prepare_router_kernels(weight):
    """A weight that fails the check stays on cuBLAS."""
    if not (
        weight.is_cuda
        and _rows_supported(weight, torch.float32)
        and torch.cuda.get_device_capability(weight.device)[0] == 9
        and weight.shape[0] % 32 == 0
        and weight.shape[1] % 64 == 0
        and weight.shape[1] // 64 >= max(_SPLITS)
    ):
        return
    # Rows in runs of 8: the bf16 weight, then its rounding error.
    hi = weight.to(torch.bfloat16)
    lo = (weight - hi.float()).to(torch.bfloat16)
    shape = (-1, 8, weight.shape[1])
    w_hilo = torch.cat([hi.view(shape), lo.view(shape)], 1).flatten(0, 1)
    key = (weight.shape, weight.device)
    if key not in _checked:
        generator = torch.Generator(device=weight.device).manual_seed(0)
        w64 = weight.double()

        def passes(gemm, n, dtype):
            x = torch.randn(
                n, weight.shape[1], device=weight.device, generator=generator
            ).to(dtype)
            out, x64 = gemm(x), x.double()
            bound = 2e-4 * (x64.abs() @ w64.abs().t()) + 1e-6
            return bool(
                torch.isfinite(out).all()
                and ((out.double() - x64 @ w64.t()).abs() <= bound).all()
            )

        # Every config this GPU picks: one (64, split) and all (128, split).
        hilo_ok = all(
            passes(lambda x: _hilo_gemm(x, w_hilo, config=c), n, torch.bfloat16)
            for c in (None, *((128, s) for s in _SPLITS))
            for n in (FP32_MAX_TOKENS + 1, 261)
        )
        fp32_ok = all(
            passes(lambda x: _fp32_gemm(x, weight), n, torch.float32)
            for n in (1, 3, FP32_MAX_TOKENS)
        )
        _checked[key] = hilo_ok, fp32_ok
    hilo_ok, fp32_ok = _checked[key]
    _prepared[weight] = w_hilo if hilo_ok else None, fp32_ok
