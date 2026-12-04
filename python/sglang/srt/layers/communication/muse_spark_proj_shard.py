"""Shard the Muse Spark MoE pooler / unpooler GEMMs across tensor-parallel ranks.

MuseSpark1xMoE runs two replicated BF16 projections in full on every TP rank: the
pooler (hidden -> expert hidden) before the experts and the unpooler (expert hidden
-> hidden) after the MoE all-reduce. Both inputs are identical on every rank, so
for large extend batches each rank computes one share and one all-gather
assembles the [T, N] product:

    rows  rank r computes token rows [r*T/W, (r+1)*T/W) against the full weight;
          the rank-major gather is already row order.
    cols  rank r computes output columns [r*N/W, (r+1)*N/W) against a zero-copy
          row block of the weight; one transpose copy restores [T, N].

Both go through the stock BF16 GEMM dispatcher. A share equals the same block of
the full GEMM only if the BLAS library picks a kernel with the same K reduction
order for the smaller shape, so binding checks every candidate token count on
this node bit for bit against the full GEMM, keeps a size only when it matches on
every rank, then runs the real gathers once and compares the assembled output
with the full GEMM. Any refusal or mismatch leaves every layer on the stock GEMM.
The candidates are the captured prefill CUDA-graph sizes (extend batches are
padded to one of them), dispatch is shape-only and identical on every rank, so
all ranks enter the same gathers. Inputs are made contiguous and 256-byte aligned
as in the startup check, since BLAS kernel choice can depend on alignment.
"""

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.srt.runtime_context import get_disagg, get_exec, get_model, get_parallel
from sglang.srt.utils.common import is_cuda, print_info_once

logger = logging.getLogger(__name__)

# Measured on H200 at TP8 (cuBLAS); re-measure for other TP sizes. At 1536 tokens
# one rank's pooler share takes 33 us against 130 us for the full GEMM, and from 1536
# up both layouts match it bit for bit; below that the all-gather eats the gain.
PROJ_SHARD_MIN_TOKENS = 1536
LAYOUTS = ("rows", "cols")
_SEED = 1234


def _share(layout: str, x: torch.Tensor, weight: torch.Tensor, rank: int, world: int):
    """This rank's share of x @ weight.T."""
    if layout == "rows":
        rows = x.shape[0] // world
        return bf16_gemm_dispatch(x[rank * rows : (rank + 1) * rows], weight, None)
    cols = weight.shape[0] // world
    return bf16_gemm_dispatch(x, weight[rank * cols : (rank + 1) * cols], None)


def _cut(layout: str, full: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """The same share cut from the full product."""
    if layout == "rows":
        rows = full.shape[0] // world
        return full[rank * rows : (rank + 1) * rows]
    cols = full.shape[1] // world
    return full[:, rank * cols : (rank + 1) * cols]


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit equality: BF16 compared as int16, so +0 and -0 differ."""
    a, b = a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    return torch.equal(a, b)


def build_table(sizes: Sequence[int], verdicts: Sequence[int]) -> Dict[int, str]:
    """{T: the first layout whose verdict is 1}; verdicts hold len(LAYOUTS) per size."""
    if len(verdicts) != len(sizes) * len(LAYOUTS):
        raise ValueError("verdicts do not match the candidate sizes")
    table = {}
    for i, tokens in enumerate(sizes):
        row = verdicts[i * len(LAYOUTS) : (i + 1) * len(LAYOUTS)]
        layout = next((name for name, ok in zip(LAYOUTS, row) if ok == 1), None)
        if layout is not None:
            table[tokens] = layout
    return table


def summary(sizes: Sequence[int], table: Dict[int, str]) -> str:
    """Each layout's sizes as runs, e.g. "rows 1536-4096 (10); stock 6144 (1)"."""
    parts = []
    for name in LAYOUTS + ("stock",):
        picked = [i for i, t in enumerate(sizes) if table.get(t, "stock") == name]
        runs, start = [], 0
        for j in range(1, len(picked) + 1):
            if j == len(picked) or picked[j] != picked[j - 1] + 1:
                lo, hi = sizes[picked[start]], sizes[picked[j - 1]]
                runs.append(str(lo) if lo == hi else f"{lo}-{hi}")
                start = j
        if picked:
            parts.append(f"{name} {','.join(runs)} ({len(picked)})")
    return "; ".join(parts)


def verify(rank: int, world: int, sizes: Sequence[int], weights) -> List[int]:
    """Per size and layout: 1 when this rank's share equals the full GEMM's block bit
    for bit, for every weight, on two input draws (normal and uniform). The BLAS
    library picks kernels by shape, dtype and alignment, not by value; a kernel with
    another reduction order changes a fraction of all outputs, so millions of
    matching elements mean the same arithmetic."""
    if not sizes:
        return []
    device = weights[0].device
    generator = torch.Generator(device=device)
    generator.manual_seed(_SEED + rank)
    top = max(sizes)
    ok = [name != "rows" or t % world == 0 for t in sizes for name in LAYOUTS]
    for draw in range(2):
        inputs = {}
        for k in sorted({w.shape[1] for w in weights}):
            shape, kw = (top, k), dict(generator=generator, device=device)
            if draw == 0:
                inputs[k] = torch.randn(shape, dtype=torch.bfloat16, **kw)
            else:
                inputs[k] = torch.rand(shape, dtype=torch.bfloat16, **kw) * 2 - 1
        i = 0
        for t in sizes:
            fulls = [(inputs[w.shape[1]][:t], w) for w in weights]
            fulls = [(x, w, bf16_gemm_dispatch(x, w, None)) for x, w in fulls]
            for name in LAYOUTS:
                for x, w, full in fulls:
                    if ok[i]:
                        share = _share(name, x, w, rank, world)
                        ok[i] = same_bits(share, _cut(name, full, rank, world))
                i += 1
            del fulls
        del inputs
    return [int(v) for v in ok]


class ProjShard:
    """The bound size -> layout table, shared by every MoE layer. A call is a
    collective over the TP group; the caller checks applies() first, which reads
    only shapes and dtypes (the same on every rank)."""

    def __init__(self, table: Dict[int, str], group, in_features: Sequence[int]):
        self.table = dict(table)
        self.group = group
        # K of the pooler and unpooler: binding checked both weights (and that every
        # layer's match the first layer's) at every size in the table.
        self.in_features = frozenset(in_features)

    def applies(self, x: torch.Tensor) -> bool:
        return (
            x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.shape[0] in self.table
            and x.shape[1] in self.in_features
        )

    def prepare(self, x: torch.Tensor, weight: torch.Tensor):
        """This rank's share and the gather buffers: every allocation of a call."""
        if not x.is_contiguous() or x.data_ptr() % 256:
            print_info_once("MoE projection sharding copies misaligned inputs")
            x = x.clone(memory_format=torch.contiguous_format)
        layout, world = self.table[x.shape[0]], self.group.world_size
        tokens, n = x.shape[0], weight.shape[0]
        local = _share(layout, x, weight, self.group.rank_in_group, world)
        out = x.new_empty((tokens, n))
        staged = out if layout == "rows" else x.new_empty((world * tokens, n // world))
        return layout, local, out, staged

    def finish(self, layout: str, out: torch.Tensor, staged: torch.Tensor):
        """The gathered shares as [T, N] (rows arrive in order)."""
        if layout == "cols":
            world, (tokens, n) = self.group.world_size, out.shape
            staged = staged.view(world, tokens, n // world).transpose(0, 1)
            out.view(tokens, world, n // world).copy_(staged)
        return out

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        layout, local, out, staged = self.prepare(x, weight)
        self.group.all_gather_into_tensor(staged, local)
        return self.finish(layout, out, staged)


def _end_to_end_cases(hook: ProjShard, weights) -> List[Tuple]:
    """Inputs identical on every rank at the smallest and largest size of each bound
    layout: (hook.prepare(x, w), the full GEMM), every buffer of the gathers."""
    sizes = []
    for name in LAYOUTS:
        bound = sorted(t for t, layout in hook.table.items() if layout == name)
        sizes += sorted({bound[0], bound[-1]}) if bound else []
    generator = torch.Generator(device=weights[0].device)
    generator.manual_seed(_SEED)
    cases = []
    for t in sizes:
        for w in weights:
            shape = (t, w.shape[1])
            x = torch.randn(shape, generator=generator, device=w.device, dtype=w.dtype)
            cases.append((hook.prepare(x, w), bf16_gemm_dispatch(x, w, None)))
    return cases


def _refusal(layers, world: int) -> Optional[str]:
    if not is_cuda() or torch.cuda.get_device_capability() != (9, 0):
        return "requires an SM90 CUDA GPU"
    if world < 2:
        return "requires tensor parallelism"
    if is_dp_attention_enabled():
        return "DP attention"
    exec_config = get_exec()
    if exec_config.deterministic.enable_deterministic_inference:
        return "deterministic inference"
    # Overlap and PD multiplexing run extends on other streams, and weights still
    # loading would race the startup check.
    for active, reason in (
        (exec_config.overlap.enable_two_batch_overlap, "two-batch overlap"),
        (exec_config.overlap.enable_single_batch_overlap, "single-batch overlap"),
        (get_disagg().enable_pdmux, "PD multiplexing"),
        (get_model().is_startup_weight_load_overlap, "startup weight-load overlap"),
    ):
        if active:
            return reason
    if exec_config.graph.cuda_graph_config.prefill.backend not in ("breakable", "full"):
        return "requires breakable or full prefill CUDA graphs"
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
            if weight.shape[0] % (world * 8) or weight.shape[1] % 8:
                return "projection shape does not divide across the TP ranks"
    return None


def _candidates() -> List[int]:
    sizes = get_exec().graph.cuda_graph_config.prefill.bs or ()
    return sorted({int(t) for t in sizes if int(t) >= PROJ_SHARD_MIN_TOKENS})


def bind_proj_shard(layers) -> Optional[ProjShard]:
    """Bind one shared hook to every MoE layer (`layer.proj_shard`), or leave them
    on the stock GEMM. A collective over the TP group: every rank calls it once,
    after loading and before KV-cache sizing and CUDA graph capture."""
    if not layers or not envs.SGLANG_OPT_MUSE_SPARK_PREFILL_PROJ_SHARD.get():
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("MoE projection sharding must bind before CUDA capture")
    group = get_parallel().tp_group
    try:
        why, sizes = _refusal(layers, group.world_size), []
        if why is None:
            sizes = _candidates()
            why = None if sizes else "no captured prefill size large enough"
    except Exception as exc:
        why, sizes = f"startup gates raised {exc!r}", []
    views = group.all_gather_object((why, sizes))
    if any(v != (None, sizes) for v in views):
        reason = why or next((v[0] for v in views if v[0]), "ranks disagree on sizes")
        logger.info("MoE projection sharding stays off: %s", reason)
        return None
    weights = (layers[0].pre_expert_proj.weight, layers[0].post_expert_proj.weight)
    try:
        verdicts = verify(group.rank_in_group, group.world_size, sizes, weights)
    except Exception as exc:
        logger.warning("MoE projection sharding startup check failed: %s", exc)
        verdicts = [0] * (len(sizes) * len(LAYOUTS))
    torch.cuda.empty_cache()
    verdicts = [min(v) for v in zip(*group.all_gather_object(verdicts))]
    table = build_table(sizes, verdicts)
    if not table:
        logger.info("MoE projection sharding stays off: no size matched bit for bit")
        return None
    hook = ProjShard(table, group, [w.shape[1] for w in weights])
    try:
        cases = _end_to_end_cases(hook, weights)
    except Exception as exc:
        logger.warning("MoE projection sharding check could not prepare: %s", exc)
        cases = None
    ok = all(group.all_gather_object(cases is not None))
    if ok:
        # Every rank holds every buffer, so every rank runs every gather; a failed
        # collective cannot be recovered from and ends startup.
        for (_, local, _, staged), _ in cases:
            group.all_gather_into_tensor(staged, local)
        try:
            for (layout, _, out, staged), full in cases:
                ok = same_bits(hook.finish(layout, out, staged), full) and ok
        except Exception as exc:
            logger.warning("MoE projection sharding check failed: %s", exc)
            ok = False
    del cases
    torch.cuda.empty_cache()
    if not all(group.all_gather_object(ok)):
        logger.warning("MoE projection sharding stays off: end-to-end check failed")
        return None
    for layer in layers:
        layer.proj_shard = hook
    logger.info("MoE projection sharding: %s", summary(sizes, table))
    return hook
