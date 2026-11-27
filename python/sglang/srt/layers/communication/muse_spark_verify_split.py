"""Column-split the Muse Spark MoE pooler / unpooler for target-verify batches on Hopper.

MuseSpark1xMoE runs two replicated BF16 projections in full on every TP rank: the
pooler (hidden -> expert hidden) before the experts and the unpooler (expert hidden
-> hidden) after the MoE all-reduce. At speculative target-verify sizes both are
weight reads, and every rank reads the same two weights in every MoE layer. Their
inputs are identical on every rank, so this runs them as stock's column-parallel
``gemm_ag`` (layers/communication/muse_spark_gemm_ag.py): each rank multiplies its
contiguous 1 / world row block of the weight and one multicast kernel gathers the
[T, N] product through the CustomAllReduceV2 push workspace. Stock already takes
that path for the unpooler at up to 8 rows on Hopper and for both projections on
SM103; here it runs on SM90 TP8 at the captured target-verify sizes only.

A slice need not equal its block of the full GEMM bit for bit: the BLAS library picks
its kernel by shape, and a narrower output can get another K split. It must keep the
full GEMM's arithmetic, though: FP32 sums of the full-K dot products, rounded once to
BF16. With torch's default allow_bf16_reduced_precision_reduction=True, cuBLASLt may
instead keep split-K partials in BF16, so binding checks every candidate size of both
projections on this node: each rank's slice (stock's gemm_local, the call the split
makes) against an FP32 product of the same rows and columns rounded once. A kernel
with FP32 partials differs from it only where the two sums straddle a BF16 rounding
boundary, by one ulp on a small fraction of the outputs; BF16 partials move about half
of all outputs by many ulps. A size binds only where every rank passes, and the
startup line says whether its slices also equal the full GEMM's blocks bit for bit
("bitwise") or not ("reordered"). Then the real gathers run once and must reproduce
every rank's slice. Any refusal or failure leaves every layer on the stock GEMMs.

The candidates are the captured target-verify CUDA-graph sizes up to the caps below
(verify batches are padded to one of them), and dispatch reads only the forward mode
and shapes, the same on every rank, so all ranks enter the same gathers.
"""

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    SMALL_PROJECTION_MAX_TOKENS,
    all_gather,
)
from sglang.srt.environ import envs
from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_ag, gemm_local
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_model,
    get_parallel,
    get_spec,
)
from sglang.srt.utils.common import is_cuda, print_info_once

logger = logging.getLogger(__name__)

# The largest target-verify batch (rows) that runs split on SM90 TP8, by output width
# N: the pooler (N = 4096) up to 256 rows, the unpooler (N = 8192) up to 64; past 64
# rows the 8192-wide gather costs more than the slice saves (H200 TP8 sweeps). The
# unpooler bound is from https://github.com/sgl-project/sglang/pull/45015 (Apache-2.0),
# whose pooler bound is 512 rows; the 256-row pooler bound is adapted from
# https://github.com/ZhimaoL/sglang commit a7571da0 (Apache-2.0). The push workspace is
# reserved for the larger of the two (2 MiB per slot).
SPLIT_MAX_TOKENS = {4096: 256, 8192: 64}
SPLIT_WORLD_SIZE = 8
# FP32-class check: at most this fraction of a slice's outputs may differ from the FP32
# product rounded once, each by at most this many BF16 ulps where |ref| >= rms(ref) / 16.
FP32_CLASS_MAX_FRACTION = 0.02
FP32_CLASS_MAX_ULP = 1
_SEED = 4321
_NAMES = {4096: "pooler", 8192: "unpooler"}


def reserve_verify_split_workspace(comm, widths: Sequence[int]) -> None:
    """Reserve push storage for the split's largest gather, during model construction
    and before capture, under reserve_projection_workspace's conditions (SM90 TP8)."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    nbytes = max((SPLIT_MAX_TOKENS.get(n, 0) * n * 2 for n in widths), default=0)
    if (
        isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.has_multicast
        and comm.world_size == SPLIT_WORLD_SIZE
        and nbytes > 0
    ):
        comm.reserve_push_capacity(nbytes)


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit equality: BF16 compared as int16, so +0 and -0 differ."""
    a, b = a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    return torch.equal(a, b)


def _ordered(t: torch.Tensor) -> torch.Tensor:
    """BF16 bit patterns mapped to integers in value order (+0 and -0 both to 0)."""
    bits = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(bits < 0, -(bits & 0x7FFF), bits)


def fp32_product(x: torch.Tensor, w_block: torch.Tensor) -> torch.Tensor:
    """x @ w_block.T summed and returned in FP32 (rounded once by the caller)."""
    if x.is_cuda:
        return torch.mm(x, w_block.t(), out_dtype=torch.float32)
    return torch.mm(x.float(), w_block.float().t())


def ulp_profile(got: torch.Tensor, ref32: torch.Tensor) -> Tuple[float, int]:
    """(fraction of outputs that differ from ref32 rounded once, the largest BF16 ulp
    distance where |ref32| >= rms(ref32) / 16)."""
    dist = (_ordered(got) - _ordered(ref32.to(torch.bfloat16))).abs()
    big = ref32.abs() >= ref32.square().mean().sqrt() / 16
    worst = int(dist[big].max().item()) if bool(big.any()) else 0
    return float((dist > 0).float().mean().item()), worst


def fp32_class(got: torch.Tensor, ref32: torch.Tensor) -> bool:
    fraction, worst = ulp_profile(got, ref32)
    return fraction <= FP32_CLASS_MAX_FRACTION and worst <= FP32_CLASS_MAX_ULP


def check_slices(comm, plan: Dict[int, Sequence[int]], weights) -> List[int]:
    """Per weight and planned size: 2 when this rank's slice equals its block of the full
    GEMM bit for bit, 1 when it is in the FP32 class, 0 otherwise, on two input draws
    (normal and uniform). The BLAS library picks kernels by shape, dtype and alignment,
    not by value, so a size that passes here keeps its arithmetic at run time."""
    rank, world = comm.rank, comm.world_size
    device = weights[0].device
    generator = torch.Generator(device=device)
    generator.manual_seed(_SEED + rank)
    verdicts = []
    for weight in weights:
        n, k = weight.shape
        sizes = plan[k]
        cols = n // world
        block = weight[rank * cols : (rank + 1) * cols]
        ok = [2] * len(sizes)
        shape = (max(sizes, default=0), k)
        for draw in range(2):
            kw = dict(dtype=torch.bfloat16, generator=generator, device=device)
            if draw == 0:
                inputs = torch.randn(shape, **kw)
            else:
                inputs = torch.rand(shape, **kw) * 2 - 1
            for i, tokens in enumerate(sizes):
                if not ok[i]:
                    continue
                x = inputs[:tokens]
                got = gemm_local(comm, x, weight)
                full = bf16_gemm_dispatch(x, weight, None)
                if not fp32_class(got, fp32_product(x, block)):
                    ok[i] = 0
                elif not same_bits(got, full[:, rank * cols : (rank + 1) * cols]):
                    ok[i] = 1
            del inputs
        verdicts += ok
    return verdicts


def build_table(plan: Dict[int, Sequence[int]], verdicts: Sequence[int]):
    """({k: bound sizes}, {k: the bound sizes whose slices are bitwise}); the verdicts
    hold one entry per planned size, in the plan's order."""
    if len(verdicts) != sum(len(s) for s in plan.values()):
        raise ValueError("verdicts do not match the planned sizes")
    table, exact, i = {}, {}, 0
    for k, sizes in plan.items():
        row = list(verdicts[i : i + len(sizes)])
        i += len(sizes)
        table[k] = [t for t, v in zip(sizes, row) if v >= 1]
        exact[k] = [t for t, v in zip(sizes, row) if v == 2]
    return table, exact


def _runs(sizes: Sequence[int], labels: Dict[int, str]) -> str:
    parts, start = [], 0
    for j in range(1, len(sizes) + 1):
        if j == len(sizes) or labels[sizes[j]] != labels[sizes[start]]:
            lo, hi = sizes[start], sizes[j - 1]
            span = str(lo) if lo == hi else f"{lo}-{hi}"
            parts.append(f"{labels[lo]} {span} ({j - start})")
            start = j
    return ", ".join(parts)


def summary(plan, table, exact, widths: Dict[int, int]) -> str:
    """e.g. "pooler reordered 8-256 (20); unpooler reordered 16-64 (7)"."""
    out = []
    for k, sizes in plan.items():
        labels = {
            t: "bitwise" if t in exact[k] else "reordered" if t in table[k] else "stock"
            for t in sizes
        }
        out.append(f"{_NAMES.get(widths[k], k)} {_runs(sizes, labels) or 'none'}")
    return "; ".join(out)


class VerifySplit:
    """The bound target-verify sizes per input width K, shared by every MoE layer. A
    call is a collective over the TP group (the multicast gather); the caller checks
    applies() first, which reads only shapes and dtypes (the same on every rank)."""

    def __init__(self, table: Dict[int, Sequence[int]], comm, line: str):
        self.table = {k: frozenset(v) for k, v in table.items() if v}
        self.comm = comm
        self.line = line

    def applies(self, x: torch.Tensor) -> bool:
        return (
            x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.shape[0] in self.table.get(x.shape[1], ())
        )

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # Once per process, at the first target-verify capture.
        print_info_once(self.line)
        if not x.is_contiguous() or x.data_ptr() % 256:
            # BLAS kernel choice can depend on alignment; the check used aligned rows.
            print_info_once(
                "Muse Spark verify projection split copies misaligned inputs"
            )
            x = x.clone(memory_format=torch.contiguous_format)
        return gemm_ag(self.comm, x, weight)


def _refusal(layers, group) -> Optional[str]:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if group.world_size != SPLIT_WORLD_SIZE:
        return "requires TP8 (the bounds were measured there)"
    if is_dp_attention_enabled():
        return "DP attention"
    exec_config = get_exec()
    if exec_config.deterministic.enable_deterministic_inference:
        return "deterministic inference"
    # Overlap and PD multiplexing run forwards on other streams, and weights still
    # loading would race the startup check.
    for active, reason in (
        (exec_config.overlap.enable_two_batch_overlap, "two-batch overlap"),
        (exec_config.overlap.enable_single_batch_overlap, "single-batch overlap"),
        (get_disagg().enable_pdmux, "PD multiplexing"),
        (get_model().is_startup_weight_load_overlap, "startup weight-load overlap"),
    ):
        if active:
            return reason
    spec = get_spec()
    if spec.speculative_algorithm is None or not spec.speculative_num_draft_tokens:
        return "requires speculative decoding (target-verify batches)"
    if spec.speculative_adaptive:
        return "adaptive speculative decoding"
    comm = group.ca_comm
    if (
        not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm.has_multicast
        or comm.config.num_push_blocks < 2
    ):
        return "requires the custom all-reduce v2 multicast push workspace"
    first = layers[0]
    for layer in layers:
        if layer.pre_expert_proj is None or layer.post_expert_proj is None:
            return "requires the pooler and unpooler"
        pairs = (
            (layer.pre_expert_proj.weight, first.pre_expert_proj.weight),
            (layer.post_expert_proj.weight, first.post_expert_proj.weight),
        )
        for weight, ref in pairs:
            if weight.dtype != torch.bfloat16 or weight.dim() != 2:
                return "projection weights must be 2-D BF16"
            if not weight.is_contiguous() or weight.data_ptr() % 256:
                return "projection weights must be contiguous and 256-byte aligned"
            if weight.shape != ref.shape or weight.device != ref.device:
                return "projection weights differ in shape or device across layers"
            n = weight.shape[0]
            if n not in SPLIT_MAX_TOKENS or n % (group.world_size * 8):
                return "projection width has no split bound or does not divide"
            if SPLIT_MAX_TOKENS[n] * n * 2 > comm.max_push_size:
                return "the push workspace was not reserved for the split"
    return None


def _candidates(layer) -> Dict[int, List[int]]:
    """{K: sizes}: the captured target-verify sizes up to each projection's bound; the
    unpooler only above stock's own gemm_ag range (SMALL_PROJECTION_MAX_TOKENS)."""
    width = int(get_spec().speculative_num_draft_tokens)
    graph_bs = get_exec().graph.cuda_graph_config.decode.bs or ()
    sizes = sorted({int(bs) * width for bs in graph_bs if int(bs) > 0})
    plan = {}
    for proj, low in (
        (layer.pre_expert_proj, 1),
        (layer.post_expert_proj, SMALL_PROJECTION_MAX_TOKENS + 1),
    ):
        n, k = proj.weight.shape
        plan[k] = [t for t in sizes if low <= t <= SPLIT_MAX_TOKENS[n]]
    return plan


def _gather_cases(hook: VerifySplit, comm, weights) -> List[Tuple]:
    """Inputs identical on every rank at the smallest and largest bound size of each
    weight: (this rank's slice, the gather's output, every rank's slice computed
    here), every allocation of the check's gathers."""
    generator = torch.Generator(device=weights[0].device)
    generator.manual_seed(_SEED)
    world, cases = comm.world_size, []
    for weight in weights:
        n, k = weight.shape
        bound = sorted(hook.table.get(k, ()))
        cols = n // world
        for tokens in sorted({bound[0], bound[-1]}) if bound else ():
            shape = (tokens, k)
            x = torch.randn(shape, generator=generator, device=weight.device)
            x = x.to(weight.dtype)
            parts = [weight[r * cols : (r + 1) * cols] for r in range(world)]
            want = torch.cat([bf16_gemm_dispatch(x, w, None) for w in parts], dim=1)
            cases.append((gemm_local(comm, x, weight), x.new_empty((tokens, n)), want))
    return cases


def bind_verify_split(layers) -> Optional[VerifySplit]:
    """Bind one shared hook to every MoE layer (`layer.verify_split`), or leave them on
    the stock GEMMs. A collective over the TP group: every rank calls it once, after
    loading and before KV-cache sizing and CUDA graph capture."""
    if not layers or not envs.SGLANG_OPT_MUSE_SPARK_VERIFY_PROJ_SPLIT.get():
        return None
    if not is_cuda() or torch.cuda.get_device_capability() != (9, 0):
        # The same on every rank of a TP group, so no collective is needed to agree.
        logger.info(
            "Muse Spark verify projection split stays off: requires an SM90 GPU"
        )
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("the verify projection split must bind before CUDA capture")
    group = get_parallel().tp_group
    try:
        why, plan = _refusal(layers, group), {}
        if why is None:
            plan = _candidates(layers[0])
            why = None if any(plan.values()) else "no captured verify size in bounds"
    except Exception as exc:
        why, plan = f"startup gates raised {exc!r}", {}
    views = group.all_gather_object((why, plan))
    if any(v != (None, plan) for v in views):
        reason = why or next((v[0] for v in views if v[0]), "ranks disagree on sizes")
        logger.info("Muse Spark verify projection split stays off: %s", reason)
        return None
    comm = group.ca_comm
    weights = (layers[0].pre_expert_proj.weight, layers[0].post_expert_proj.weight)
    try:
        verdicts = check_slices(comm, plan, weights)
    except Exception as exc:
        logger.warning(
            "Muse Spark verify projection split startup check failed: %s", exc
        )
        verdicts = [0] * sum(len(s) for s in plan.values())
    torch.cuda.empty_cache()
    verdicts = [min(v) for v in zip(*group.all_gather_object(verdicts))]
    table, exact = build_table(plan, verdicts)
    if not any(table.values()):
        logger.info(
            "Muse Spark verify projection split stays off: no slice kept FP32 sums"
        )
        return None
    widths = {w.shape[1]: w.shape[0] for w in weights}
    line = "Muse Spark verify projection split: " + summary(plan, table, exact, widths)
    hook = VerifySplit(table, comm, line)
    try:
        cases = _gather_cases(hook, comm, weights)
    except Exception as exc:
        logger.warning(
            "Muse Spark verify projection split check could not prepare: %s", exc
        )
        cases = None
    ok = all(group.all_gather_object(cases is not None))
    if ok:
        # Every rank holds every buffer, so every rank runs every gather (stock's, as
        # gemm_ag runs it); a failed collective cannot be recovered from and ends startup.
        for local, out, _ in cases:
            all_gather(comm, local, out)
        try:
            for _, out, want in cases:
                # The gather marks arrival by storing +0.0 as -0.0: compare values.
                ok = torch.equal(out, want) and ok
        except Exception as exc:
            logger.warning("Muse Spark verify projection split check failed: %s", exc)
            ok = False
    del cases
    torch.cuda.empty_cache()
    if not all(group.all_gather_object(ok)):
        logger.warning(
            "Muse Spark verify projection split stays off: a gather differed"
        )
        return None
    for layer in layers:
        layer.verify_split = hook
    logger.info("%s", line)
    return hook
