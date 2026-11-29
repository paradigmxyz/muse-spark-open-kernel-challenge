"""One launch for Muse Spark's MoE pooler and router at decode / verify sizes on Hopper.

Stock runs the pooler (``pre_expert_proj``, BF16 8192 -> 4096) on the main stream and the FP32 router
(8192 -> 256 logits) on a side stream. Here the router's FP32 weight is split once into the BF16 hi + lo
pair that ``MuseSpark1xRouter.forward_split2`` uses (stored as interleaved row pairs), and one skinny
wgmma kernel (``muse_spark_skinny_gemm.cu``) streams the pooler weight and the pairs in one launch:

    expert_input = x @ W_pool^T                    BF16 out, FP32 accumulation (as cuBLAS)
    logits       = x @ hi^T + x @ lo^T             each half accumulated in FP32, summed in FP32

That covers up to 128 tokens; up to 256 the pooler stays on cuBLAS and the router runs as one cuBLAS
GEMM over the pairs, both on the main stream. When the pooler runs column-parallel (``gemm_ag``), the
kernel streams this rank's pooler slice and the router pairs; the router rows are tiled the same way
whatever the pooler rows, so every rank computes bit-identical logits and routes identically. Routing
runs the stock ``FusedMuseSparkRouting`` (exact top-k). Up to 8 tokens stock routes the unrounded FP32
pre-norm values through an FP32 GEMM, so those token counts keep the stock path; from 9 tokens on,
stock's own router also reads the BF16 activations.

Memory: the pair buffer replaces the router's own split2 cache (whose two halves become views of it),
so this adds nothing over stock; the pooler weight is used in place.

Scope: SM90 with at least 132 SMs (the configs below are tuned on H200), hidden 8192, expert width
4096, 256 experts, BF16 activations.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional, Tuple

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import all_gather
from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_ag
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

logger = logging.getLogger(__name__)

HIDDEN_SIZE = 8192
EXPERT_HIDDEN_SIZE = 4096
NUM_EXPERTS = 256
# Up to 8 tokens keep stock: there the router reads the unrounded FP32 pre-norm values.
MIN_TOKENS = 9
MAX_TOKENS = 256
# Largest token count per kernel config -> (NT, consumer warpgroups, K boxes per stage, weight rows per CTA,
# CTAs per cluster along K). Measured on H200 with a cold L2; a fixed table keeps every rank on the same
# summation order, so replicated ranks route identically.
_KERNEL_CONFIGS = (
    (8, (8, 2, 4, 128, 3)),
    (16, (16, 2, 4, 128, 3)),
    (32, (32, 2, 2, 128, 3)),
    (64, (64, 2, 2, 128, 3)),
    (128, (128, 2, 1, 128, 3)),
)
# A 4096 / world pooler slice (TP4 / TP8) plus the router: fewer rows, so a wider split along K.
_SLICE_KERNEL_CONFIGS = tuple((t, cfg[:4] + (8,)) for t, cfg in _KERNEL_CONFIGS)

_KERNEL_PATH = (
    Path(__file__).resolve().parents[3] / "kernels" / "jit" / "csrc" / "gemm" / "muse_spark_skinny_gemm.cu"
)
_module = None
_module_failed = False
_module_lock = threading.Lock()
_self_test_passed: Optional[bool] = None


def _wgmma_wrapper(n: int) -> str:
    """Wgmma<n>::mma: m64 n{n} k16, BF16 operands from shared memory, FP32 accumulators in registers."""
    regs = n // 2
    outs = ", ".join(f"%{i}" for i in range(regs))
    operands = ", ".join(f'"+f"(d[{i}])' for i in range(regs))
    return (
        f"template <> struct Wgmma<{n}> {{\n"
        f"  static __device__ __forceinline__ void mma(float* d, uint64_t a, uint64_t b) {{\n"
        f'    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{regs + 2}, 0;\\n"\n'
        f'                 "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, '
        f'%{regs}, %{regs + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
        f"                 : {operands}\n"
        f'                 : "l"(a), "l"(b), "r"(1));\n'
        f"  }}\n}};\n"
    )


def _load_module():
    global _module, _module_failed
    with _module_lock:
        if _module is None and not _module_failed:
            from torch.utils.cpp_extension import load_inline

            configs = _KERNEL_CONFIGS + _SLICE_KERNEL_CONFIGS
            nts = sorted({cfg[0] for _, cfg in configs})
            dispatch = " ".join(
                f"MUSE_SKINNY_DISPATCH({nt}, {ncwg}, {ksub})"
                for nt, ncwg, ksub in sorted({cfg[:3] for _, cfg in configs})
            )
            source = (
                _KERNEL_PATH.read_text()
                .replace("@@WGMMA@@", "\n".join(_wgmma_wrapper(n) for n in nts))
                .replace("@@CONFIGS@@", dispatch)
            )
            try:
                _module = load_inline(
                    name="sglang_muse_spark_skinny_gemm",
                    cpp_sources=(
                        "void skinny_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor w2,"
                        " torch::Tensor out, torch::Tensor out2, int64_t nt, int64_t ncwg,"
                        " int64_t ksub, int64_t rv, int64_t splits);"
                    ),
                    cuda_sources=source,
                    functions=["skinny_gemm"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                    verbose=False,
                )
            except Exception as e:  # noqa: BLE001 -- any build failure keeps the stock path
                logger.warning("Muse Spark fused pooler/router kernel unavailable: %s", e)
                _module_failed = True
    return _module


def _device_supported(device: torch.device) -> bool:
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return False
    return torch.cuda.get_device_properties(device).multi_processor_count >= 132


def supports(moe) -> bool:
    """Whether ``moe`` (a MuseSpark1xMoE) has the pooler and router shapes this path is built for."""
    pooler = getattr(moe, "pre_expert_proj", None)
    gate = getattr(moe, "gate", None)
    if not isinstance(pooler, torch.nn.Linear) or gate is None:
        return False
    w, r = pooler.weight, gate.weight
    return (
        getattr(moe, "router_in_fp32", False)
        and w.is_cuda
        and w.is_contiguous()
        and w.dtype == torch.bfloat16
        and tuple(w.shape) == (EXPERT_HIDDEN_SIZE, HIDDEN_SIZE)
        and r.dtype == torch.float32
        and tuple(r.shape) == (NUM_EXPERTS, HIDDEN_SIZE)
        and r.device == w.device
        and _device_supported(w.device)
    )


@torch.no_grad()
def prepare(moe) -> None:
    """Split the router weight into hi/lo row pairs after weight loading (idempotent); self-test once."""
    global _self_test_passed
    moe._router_pairs = None
    if not supports(moe):
        return
    w = moe.gate.weight.data
    hi = w.to(torch.bfloat16)
    pairs = torch.stack((hi, (w - hi.float()).to(torch.bfloat16)), dim=1)  # [experts, 2, hidden]
    # The router's own split2 path (prefill) reads the same halves instead of building its own copy.
    moe.gate.set_split2_weights(pairs[:, 0].t(), pairs[:, 1].t())
    moe._router_pairs = pairs.view(2 * NUM_EXPERTS, HIDDEN_SIZE)
    moe._router_pairs_version = _router_version(moe)
    if _self_test_passed is None:
        _self_test_passed = _load_module() is not None and _self_test(moe)
        # The router feeds expert parallelism: all ranks must take the same path.
        if torch.distributed.is_initialized():
            from sglang.srt.distributed.parallel_state import get_tp_group

            ok = torch.tensor([int(_self_test_passed)])
            torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN, group=get_tp_group().cpu_group)
            _self_test_passed = bool(ok.item())
        if _self_test_passed:
            logger.info("Muse Spark: pooler and router run as one GEMM for %d-%d tokens", MIN_TOKENS, MAX_TOKENS)
    if not _self_test_passed:
        moe._router_pairs = None


def _self_test(moe) -> bool:
    """Once per process: every config against FP64 on synthetic tokens; a mismatch keeps the stock path."""
    dev = moe._router_pairs.device
    gen = torch.Generator(device=dev).manual_seed(0)
    for t in (MIN_TOKENS, 13, 32, 64, 128, 200):
        x = torch.randn(t, HIDDEN_SIZE, generator=gen, device=dev).to(torch.bfloat16)
        out = forward(moe, x)
        if out is None:
            logger.warning("Muse Spark fused pooler/router declined %d test tokens; using stock path", t)
            return False
        rows = slice(EXPERT_HIDDEN_SIZE - 512, EXPERT_HIDDEN_SIZE)  # the last pooler row blocks suffice
        weight = moe.pre_expert_proj.weight[rows]
        ref_pool = x.double() @ weight.double().t()
        ref_logits = x.double() @ moe.gate.weight.double().t()
        e_pool = e_logits = 0.0
        sliced = _run_slice(x, weight, moe._router_pairs)  # the column-parallel configs (None above 128)
        for pooled, logits in [(out[0][:, rows], out[1])] + ([sliced] if sliced is not None else []):
            e_pool = max(e_pool, (pooled.double() - ref_pool).norm() / ref_pool.norm().clamp_min(1e-30))
            e_logits = max(e_logits, (logits.double() - ref_logits).norm() / ref_logits.norm().clamp_min(1e-30))
        if not (e_pool < 1e-2 and e_logits < 1e-4):
            logger.warning(
                "Muse Spark fused pooler/router self-test failed at %d tokens (%.2e, %.2e); using stock path",
                t,
                e_pool,
                e_logits,
            )
            return False
    return True


def _router_version(moe) -> Tuple[int, int]:
    # The parameter's own counter: ``.data`` views start a fresh one, so in-place loads would not show there.
    return moe.gate.weight.data_ptr(), moe.gate.weight._version


def active(moe, num_tokens: int) -> bool:
    """Whether ``forward`` will serve this many tokens (so the stock FP32 router input can be skipped)."""
    return (
        getattr(moe, "_router_pairs", None) is not None
        and MIN_TOKENS <= num_tokens <= MAX_TOKENS
        and moe._router_pairs_version == _router_version(moe)
    )


def _run_kernel(configs, x, weight, pairs) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    t = x.shape[0]
    for max_tokens, (nt, ncwg, ksub, rv, splits) in configs:
        if t <= max_tokens:
            pooled = torch.empty(t, weight.shape[0], dtype=torch.bfloat16, device=x.device)
            logits = torch.empty(t, NUM_EXPERTS, dtype=torch.float32, device=x.device)
            _module.skinny_gemm(x, weight, pairs, pooled, logits, nt, ncwg, ksub, rv, splits)
            return pooled, logits
    return None


def _run_slice(x, weight, pairs):
    return _run_kernel(_SLICE_KERNEL_CONFIGS, x, weight, pairs)


def forward(
    moe, hidden_states: torch.Tensor, gather_comm=None
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(expert_input bf16 [T, 4096], router logits fp32 [T, 256]), or None to take the stock path.
    """
    if not (
        hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and hidden_states.shape[1] == HIDDEN_SIZE
        and active(moe, hidden_states.shape[0])
        and moe.pre_expert_proj.weight.is_contiguous()
    ):
        return None
    x = hidden_states.contiguous()
    t = x.shape[0]
    weight, pairs = moe.pre_expert_proj.weight, moe._router_pairs
    if gather_comm is None:
        out = _run_kernel(_KERNEL_CONFIGS, x, weight, pairs)
        if out is not None:
            return out
        pooled = bf16_gemm_dispatch(x, weight, None)
    else:
        n = EXPERT_HIDDEN_SIZE // gather_comm.world_size
        local = weight[gather_comm.rank * n : (gather_comm.rank + 1) * n]
        out = _run_slice(x, local, pairs)
        if out is not None:
            pooled = torch.empty(t, EXPERT_HIDDEN_SIZE, dtype=torch.bfloat16, device=x.device)
            return all_gather(gather_comm, out[0], pooled), out[1]
        pooled = gemm_ag(gather_comm, x, weight)
    halves = torch.mm(x, pairs.t(), out_dtype=torch.float32).view(t, NUM_EXPERTS, 2)
    return pooled, halves[..., 0] + halves[..., 1]
