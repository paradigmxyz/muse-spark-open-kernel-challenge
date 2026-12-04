"""Load-time gate for the Hopper NVFP4 W4A16 MoE op (``sglang.kernels.ops.moe.nvfp4_w4a16_sm90``).

The op reads its own weight layout, which Marlin cannot read, so a layer that takes it has no second backend to fall
back to at run time. ``nvfp4_w4a16_sm90_usable`` therefore decides once per process and expert shape, before any
weight is repacked: it builds the op (which includes the SASS check of its register-input wgmmas) and runs it at
that shape on three synthetic experts against the torch reference below. A build that fails or is refused, a mismatch or
an error keeps the caller on its other backend. A CUDA fault or a hang inside the kernels cannot be recovered from
in the process: the fault is raised here, before any weight is touched, instead of at a later CUDA call.
"""

from __future__ import annotations

import functools
import itertools
import logging
import math

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.common import get_device_capability, is_cuda

logger = logging.getLogger(__name__)

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _synthetic_checkpoint(
    num_experts: int, hidden: int, intermediate: int, generator: torch.Generator
) -> dict:
    """ModelOpt-layout experts with random codes and block scales in [8, 448].

    The global scales are BF16 values and one per expert stands for both halves of w13: the convention of the
    W4A16 paths that carry a single global scale per expert and GEMM (Marlin, and Muse Spark on this op).
    """
    device = generator.device
    checkpoint = {}
    for name, rows, cols in (
        ("w13", 2 * intermediate, hidden),
        ("w2", hidden, intermediate),
    ):
        checkpoint[name + "_weight"] = torch.randint(
            0,
            256,
            (num_experts, rows, cols // 2),
            dtype=torch.uint8,
            generator=generator,
            device=device,
        )
        block_scale = torch.exp2(
            6.5
            + torch.rand(
                (num_experts, rows, cols // 16),
                dtype=torch.float32,
                generator=generator,
                device=device,
            )
        ).clamp(8.0, 448.0)
        block_scale = block_scale.to(torch.float8_e4m3fn)
        # Keeps the GEMM outputs of unit-variance inputs near unit variance.
        global_scale = 1.0 / math.sqrt(
            8.6 * float(block_scale.float().pow(2).mean()) * cols
        )
        spread = torch.randn(
            (num_experts,), dtype=torch.float32, generator=generator, device=device
        )
        checkpoint[name + "_weight_scale"] = block_scale
        checkpoint[name + "_weight_scale_2"] = (
            (global_scale * torch.exp(0.5 * spread)).to(torch.bfloat16).float()
        )
    return checkpoint


def _dequantize(weight: torch.Tensor, block_scale: torch.Tensor) -> torch.Tensor:
    """One expert's packed E2M1 codes [N, K / 2] and E4M3 block scales [N, K / 16] -> FP32 [N, K], exactly."""
    table = torch.tensor(
        _E2M1 + tuple(-v for v in _E2M1), dtype=torch.float32, device=weight.device
    )
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2)
    return table[codes.long()] * block_scale.float().repeat_interleave(16, dim=-1)


def _expert_reference(x: torch.Tensor, checkpoint: dict, expert: int) -> torch.Tensor:
    """W2 (silu(W1 x) * (W3 x)) of one expert for the rows of x (BF16), in FP32 and rounded to BF16 where the op
    rounds: the GEMM1 output, the activation product and the GEMM2 output."""
    bf16 = torch.bfloat16
    intermediate = checkpoint["w2_weight"].shape[-1] * 2
    w13 = _dequantize(
        checkpoint["w13_weight"][expert], checkpoint["w13_weight_scale"][expert]
    )
    gate_up = (x.float() @ w13.T) * checkpoint["w13_weight_scale_2"][expert]
    del w13
    gate_up = gate_up.to(bf16).float()
    gate, up = gate_up[:, :intermediate], gate_up[:, intermediate:]
    inter = (torch.nn.functional.silu(gate) * up).to(bf16).float()
    w2 = _dequantize(
        checkpoint["w2_weight"][expert], checkpoint["w2_weight_scale"][expert]
    )
    return ((inter @ w2.T) * checkpoint["w2_weight_scale_2"][expert]).to(bf16)


_NUM_EXPERTS = 3
# Tokens per call and how many of them route to each expert. Together the calls reach the kernels' MMA widths (8 and
# 16 by mma.sync; 24 to 128 by wgmma, on full and on partly filled tiles), an expert with no route, a call with no
# local route at all, an expert with several token tiles, and both route planners (one block up to 1,024 routes,
# several above). Each runs on both kernels (one CTA per tile, CTA pairs) and in both row modes.
_CALLS = (
    (3, (3, 0, 1)),
    (8, (0, 0, 0)),
    (64, (24, 9, 56)),
    (64, (32, 64, 40)),
    (128, (128, 100, 16)),
    (300, (300, 72, 0)),
)
# The 300-token call again on one CTA and on one CTA pair: every tile goes through the same 8-slot tile queue, which
# wraps 24 and 12 times.
_ONE_CTA_CALL = (300, (300, 72, 0))
# A prefill-sized call as serving issues it: 20,480 routes, so the op picks the CTA-pair kernel by itself, every
# CTA pair takes many tiles and the route planner runs on many blocks. About 1.5 GB of temporaries at hidden =
# intermediate = 4096, half of what one 16,384-token prefill chunk allocates in the op or in Marlin.
_LARGE_CALL = (4096, (4096, 1500, 129))
# Relative L2 error allowed, per route and over all routes of a call. The op and the reference use the same weights,
# scales and BF16 rounding points, so they differ by FP32 summation order alone, which flips the BF16 rounding of
# under 1% of the elements by one ulp. Against an FP64 evaluation of the same contract the reference is off by 2.5e-4
# over a call at hidden = intermediate = 4096 (less at smaller shapes), so the per-call bound leaves a factor of 6; a
# dropped K chunk, a wrong expert, a wrong row or a global scale one BF16 ulp off is several times above it. A single
# route can be off by a few 1e-3 from the flips alone, so the per-route bound only catches a route that is wrong
# while the call's other routes hide it. The check is not fine enough to see a rare race.
_ROUTE_TOLERANCE = 2e-2
_CALL_TOLERANCE = 1.5e-3
_SENTINEL = 7.0


def _self_check(hidden: int, intermediate: int) -> None:
    """Raise unless the op matches the reference on every call of ``_CALLS``."""
    from sglang.kernels.ops.moe.nvfp4_w4a16_sm90 import _run
    from sglang.kernels.ops.quantization.nvfp4_sm90_repack import (
        repack_modelopt_nvfp4_moe_for_sm90,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(0)
    checkpoint = _synthetic_checkpoint(_NUM_EXPERTS, hidden, intermediate, generator)
    experts = repack_modelopt_nvfp4_moe_for_sm90(**checkpoint)
    # The CTA-pair kernel (taken from 16,384 routes) needs an even number of 256-row blocks in both GEMMs.
    variants = ["single"]
    if (2 * intermediate // 256) % 2 == 0 and (hidden // 256) % 2 == 0:
        variants.append("pair")
    # (variant, CTAs or 0 for one per SM, zero_other_routes) of every run of a call.
    one_cta = {"single": 1, "pair": 2}
    cases = [
        (call, list(itertools.product(variants, (0,), (True, False))))
        for call in _CALLS
    ]
    cases.append((_ONE_CTA_CALL, [(v, one_cta[v], False) for v in variants]))
    cases.append((_LARGE_CALL, [("auto", 0, False)]))
    for (num_tokens, counts), runs in cases:
        x = torch.randn(
            (num_tokens, hidden),
            dtype=torch.float32,
            generator=generator,
            device=device,
        ).to(torch.bfloat16)
        tokens = torch.arange(num_tokens, device=device)
        # One slot per expert, then two slots of other ranks' routes: SGLang's -1 and an id past the local experts.
        ids = torch.full(
            (num_tokens, _NUM_EXPERTS + 2), -1, dtype=torch.int32, device=device
        )
        for expert, count in enumerate(counts):
            ids[:, expert] = torch.where(tokens < count, expert, -1)
        ids[:, -1] = _NUM_EXPERTS + 5
        reference = [
            _expert_reference(x[:count], checkpoint, expert).float()
            for expert, count in enumerate(counts)
            if count
        ]
        other = (ids < 0) | (ids >= _NUM_EXPERTS)
        # With zero_other_routes the rows of other ranks' routes must come back as zeros, without it untouched.
        for variant, ctas, zero_other_routes in runs:
            out = torch.full(
                (num_tokens * ids.shape[1], hidden),
                _SENTINEL,
                dtype=torch.bfloat16,
                device=device,
            )
            _run(
                x,
                ids,
                experts,
                out=out,
                zero_other_routes=zero_other_routes,
                variant=variant,
                ctas=ctas,
            )
            # A fault inside the kernels is reported here, not at some later CUDA call.
            torch.cuda.synchronize(device)
            out = out.view(num_tokens, ids.shape[1], hidden)
            case = (
                f"{variant} kernel, {ctas or 'all'} CTAs, {num_tokens} tokens, "
                f"zero_other_routes={zero_other_routes}"
            )
            if reference:  # a call without local routes has nothing to compare
                difference = torch.cat(
                    [
                        out[:count, expert].float()
                        for expert, count in enumerate(counts)
                        if count
                    ]
                )
                want = torch.cat(reference)
                difference -= want
                route_error = difference.norm(dim=-1) / want.norm(dim=-1)
                call_error = difference.norm() / want.norm()
                if not bool(
                    (route_error < _ROUTE_TOLERANCE).all()
                    & (call_error < _CALL_TOLERANCE)
                ):
                    raise RuntimeError(
                        f"output mismatch against the reference ({case}): relative error "
                        f"{float(call_error):.3g} over the call, up to {float(route_error.max()):.3g} for one route"
                    )
            if not bool(
                (out[other] == (0.0 if zero_other_routes else _SENTINEL)).all()
            ):
                raise RuntimeError(f"wrong rows for other ranks' routes ({case})")
        del x, ids, reference, other, out


def _cuda_context_usable() -> bool:
    try:
        torch.cuda.synchronize()
        torch.zeros(1, device="cuda").item()
    except Exception:
        return False
    return True


@functools.lru_cache(maxsize=None)
def nvfp4_w4a16_sm90_usable(hidden_size: int, intermediate_size: int) -> bool:
    """Whether this process can run NVFP4 experts of the given shape with the Hopper NVFP4 W4A16 MoE op.

    Needs an sm_90 GPU, a hidden size that is a multiple of 256 and an intermediate size that is a multiple of 128,
    and the op has to build and pass the self-check. ``SGLANG_ENABLE_NVFP4_W4A16_SM90_MOE=0`` turns the op off.
    """
    if not envs.SGLANG_ENABLE_NVFP4_W4A16_SM90_MOE.get():
        return False
    if not is_cuda() or get_device_capability() != (9, 0):
        return False
    if hidden_size % 256 or intermediate_size % 128:
        return False
    try:
        _self_check(hidden_size, intermediate_size)
    except Exception as e:
        if not _cuda_context_usable():
            raise RuntimeError(
                "The self-check of the Hopper NVFP4 W4A16 MoE kernel left the CUDA context unusable, so this "
                "process cannot continue on another backend. Set SGLANG_ENABLE_NVFP4_W4A16_SM90_MOE=0 to skip "
                "the kernel."
            ) from e
        logger.warning(
            "The Hopper NVFP4 W4A16 MoE kernel is not usable here (hidden %d, intermediate %d), "
            "so NVFP4 experts stay on Marlin. Got error: %s",
            hidden_size,
            intermediate_size,
            e,
        )
        torch.cuda.empty_cache()
        return False
    torch.cuda.empty_cache()
    logger.info(
        "NVFP4 experts (hidden %d, intermediate %d) run on the Hopper NVFP4 W4A16 MoE kernel.",
        hidden_size,
        intermediate_size,
    )
    return True
