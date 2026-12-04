"""Split the DFlash draft's replicated context projection across TP ranks.

The draft projects the concatenated target taps (num_context_features * hidden
wide) to its hidden size with ``fc``, a plain ``nn.Linear`` that every TP rank
runs in full on the same input. With SGLANG_OPT_DFLASH_SPLIT_FC each rank
computes one share of ``F.linear(x, fc.weight)`` and one all-gather assembles
the [M, N] product:

    rows    rank r projects token rows [r*M/W, (r+1)*M/W) against the full
            weight; the rank-major gather is already row order.
    cols    rank r computes output columns [r*N/W, (r+1)*N/W) against a
            zero-copy row block of the weight; one transpose copy restores
            [M, N].
    slices  cols for at most SLICE_MAX_TOKENS rows, each slice accumulated and
            stored in FP32, then rounded once to BF16.

Extends at the chunked-prefill size (every chunk of a long prompt projects that
many rows) take rows or cols and keep stock's product bit for bit. A share
equals its block of the full product only if cuBLAS picks a kernel with the
same K reduction order for the smaller shape, so binding checks the size on
this node bit for bit against the full ``F.linear`` on every rank (two input
draws), keeps a layout only when it matches on every rank, then runs the real
gathers once and compares the assembled output with the full product.

Decode-sized projections read the whole weight for a few rows, so they take
slices: every output keeps its full-K FP32 dot product and one rounding, but
cuBLAS may split K differently for a slice than for the full GEMM, so the result
need not be bitwise equal to it. Binding runs the real gathers against every
rank's slices and reports whether they are bitwise equal on this node.

Any refusal or failed check leaves ``fc`` replicated. Dispatch reads only
shapes and dtypes, which are identical on every rank, so all ranks enter the
same gathers.
"""

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_model,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils import is_cuda
from sglang.srt.utils.common import print_info_once

logger = logging.getLogger(__name__)

# Up to this many rows the replicated GEMM streams its whole weight for a few
# rows and a slice reads 1 / world of it; stock's replicated Muse Spark
# projections take column slices at the same bound (SMALL_PROJECTION_MAX_TOKENS).
SLICE_MAX_TOKENS = 8
_LAYOUTS = ("rows", "cols")
_PARTS = ("extend", "slices")
_SEED = 1234


def _share(
    *, layout: str, x: torch.Tensor, weight: torch.Tensor, rank: int, world: int
):
    """This rank's share of F.linear(x, weight), the replicated fc's product."""
    if layout == "rows":
        rows = x.shape[0] // world
        return F.linear(x[rank * rows : (rank + 1) * rows], weight)
    cols = weight.shape[0] // world
    return F.linear(x, weight[rank * cols : (rank + 1) * cols])


def _cut(*, layout: str, full: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """The same share cut from the full product."""
    if layout == "rows":
        rows = full.shape[0] // world
        return full[rank * rows : (rank + 1) * rows]
    cols = full.shape[1] // world
    return full[:, rank * cols : (rank + 1) * cols]


def _slice(*, x: torch.Tensor, weight: torch.Tensor, rank: int, world: int):
    """This rank's [M, N / world] column slice: FP32 accumulation and output,
    then one rounding to the input dtype."""
    cols = weight.shape[0] // world
    block = weight[rank * cols : (rank + 1) * cols]
    return torch.mm(x, block.t(), out_dtype=torch.float32).to(x.dtype)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit equality: BF16 compared as int16, so +0 and -0 differ."""
    a, b = a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    return torch.equal(a, b)


def _build_table(*, sizes: Sequence[int], verdicts: Sequence[int]) -> Dict[int, str]:
    """{M: the first layout whose verdict is 1}; len(_LAYOUTS) verdicts per size."""
    if len(verdicts) != len(sizes) * len(_LAYOUTS):
        raise ValueError("verdicts do not match the candidate sizes")
    table = {}
    for i, tokens in enumerate(sizes):
        row = verdicts[i * len(_LAYOUTS) : (i + 1) * len(_LAYOUTS)]
        layout = next((name for name, ok in zip(_LAYOUTS, row) if ok == 1), None)
        if layout is not None:
            table[tokens] = layout
    return table


def _summary(
    *, sizes: Sequence[int], table: Dict[int, str], slices: bool, slices_exact: bool
) -> str:
    """E.g. "rows 8192; slices 1-8 rows (bitwise)"; "(reordered)" when the slices
    differ from the full GEMM on this node."""
    parts = [f"{table.get(t, 'stock')} {t}" for t in sizes] or ["no extend size"]
    if slices:
        how = "bitwise" if slices_exact else "reordered"
        parts.append(f"slices 1-{SLICE_MAX_TOKENS} rows ({how})")
    else:
        parts.append("slices off")
    return "; ".join(parts)


def _verify(
    *, rank: int, world: int, sizes: Sequence[int], weight: torch.Tensor
) -> List[int]:
    """Per size and layout: 1 when this rank's share equals its block of the full
    F.linear bit for bit, on two input draws (normal and uniform). cuBLAS picks
    kernels by shape, dtype and alignment, not by value; a kernel with another
    reduction order changes a fraction of all outputs, so millions of matching
    elements mean the same arithmetic."""
    if not sizes:
        return []
    generator = torch.Generator(device=weight.device)
    generator.manual_seed(_SEED + rank)
    shape = (max(sizes), weight.shape[1])
    ok = [name != "rows" or t % world == 0 for t in sizes for name in _LAYOUTS]
    for draw in range(2):
        kw = dict(generator=generator, device=weight.device, dtype=weight.dtype)
        x = torch.randn(shape, **kw) if draw == 0 else torch.rand(shape, **kw) * 2 - 1
        i = 0
        for t in sizes:
            full = F.linear(x[:t], weight)
            for name in _LAYOUTS:
                if ok[i]:
                    share = _share(
                        layout=name, x=x[:t], weight=weight, rank=rank, world=world
                    )
                    ok[i] = _same_bits(
                        share, _cut(layout=name, full=full, rank=rank, world=world)
                    )
                i += 1
            del full
        del x
    return [int(v) for v in ok]


class SplitFc:
    """The bound shares of a draft's fc. A call is a collective over the TP
    group; the caller checks applies() first, which reads only shapes and
    dtypes (the same on every rank)."""

    def __init__(self, *, table: Dict[int, str], slices: bool, group, in_features: int):
        self.table = dict(table)
        self.slices = slices
        self.group = group
        self.in_features = in_features

    def layout(self, x: torch.Tensor) -> Optional[str]:
        if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] != self.in_features:
            return None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None  # bound and checked eagerly; a captured call keeps the fc
        tokens = x.shape[0]
        if tokens in self.table:
            return self.table[tokens]
        if self.slices and 0 < tokens <= SLICE_MAX_TOKENS:
            return "slices"
        return None

    def applies(self, x: torch.Tensor) -> bool:
        return self.layout(x) is not None

    def prepare(self, x: torch.Tensor, weight: torch.Tensor):
        """This rank's share and the gather buffers: every allocation of a call."""
        layout = self.layout(x)
        if not x.is_contiguous() or x.data_ptr() % 256:
            print_info_once("DFLASH split fc copies misaligned inputs")
            x = x.clone(memory_format=torch.contiguous_format)
        rank, world = self.group.rank_in_group, self.group.world_size
        if layout == "slices":
            local = _slice(x=x, weight=weight, rank=rank, world=world)
        else:
            local = _share(layout=layout, x=x, weight=weight, rank=rank, world=world)
        tokens, n = x.shape[0], weight.shape[0]
        out = x.new_empty((tokens, n))
        staged = out if layout == "rows" else x.new_empty((world * tokens, n // world))
        return layout, local, out, staged

    def finish(self, layout: str, out: torch.Tensor, staged: torch.Tensor):
        """The gathered shares as [M, N] (rows arrive in order)."""
        if layout != "rows":
            world, (tokens, n) = self.group.world_size, out.shape
            staged = staged.view(world, tokens, n // world).transpose(0, 1)
            out.view(tokens, world, n // world).copy_(staged)
        return out

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        layout, local, out, staged = self.prepare(x, weight)
        self.group.all_gather_into_tensor(staged, local)
        return self.finish(layout, out, staged)


def _refusal(*, model, world: int) -> Optional[str]:
    if not is_cuda():
        return "requires a CUDA GPU"
    parallel = get_parallel()
    if (
        parallel.attn_dp_enabled
        or parallel.attn_cp_size > 1
        or parallel.enable_prefill_cp
    ):
        return "attention DP or context parallel (TP ranks can hold different tokens)"
    if parallel.pp_size > 1:
        return "pipeline parallelism"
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
    if (
        not isinstance(model, DFlashDraftModel)
        or type(model).project_target_hidden
        is not DFlashDraftModel.project_target_hidden
    ):
        return "the draft has its own context projection"
    # Exactly nn.Linear without bias: the shares reproduce F.linear(x, weight).
    if type(model.fc) is not nn.Linear or model.fc.bias is not None:
        return "requires an unquantized fc without bias"
    weight = model.fc.weight
    if weight.dtype != torch.bfloat16 or weight.dim() != 2:
        return "the fc weight must be 2-D BF16"
    if not weight.is_contiguous() or weight.data_ptr() % 256:
        return "the fc weight must be contiguous and 256-byte aligned"
    if weight.shape[0] % (world * 8) or weight.shape[1] % 8:
        return "the fc shape does not divide across the TP ranks"
    return None


def _candidates(world: int) -> List[int]:
    tokens = get_schedule().chunked_prefill_size
    return (
        [int(tokens)] if tokens and int(tokens) > 0 and int(tokens) % world == 0 else []
    )


def _agreed_gates(*, model, group) -> Tuple[Optional[str], List[int]]:
    """(refusal or None, the candidate extend sizes), the same on every rank."""
    try:
        why, sizes = _refusal(model=model, world=group.world_size), []
        if why is None:
            sizes = _candidates(group.world_size)
    except Exception as exc:
        why, sizes = f"startup gates raised {exc!r}", []
    views = group.all_gather_object((why, sizes))
    if any(v != (None, sizes) for v in views):
        return why or next((v[0] for v in views if v[0]), "ranks disagree on sizes"), []
    return None, sizes


def _bitwise_table(
    *, group, sizes: Sequence[int], weight: torch.Tensor
) -> Dict[int, str]:
    """The extend sizes whose shares match the full product on every rank."""
    try:
        verdicts = _verify(
            rank=group.rank_in_group, world=group.world_size, sizes=sizes, weight=weight
        )
    except Exception as exc:
        logger.warning("DFLASH split fc startup check failed: %s", exc)
        verdicts = [0] * (len(sizes) * len(_LAYOUTS))
    torch.cuda.empty_cache()
    verdicts = [min(v) for v in zip(*group.all_gather_object(verdicts))]
    return _build_table(sizes=sizes, verdicts=verdicts)


def _end_to_end_cases(*, hook: SplitFc, weight: torch.Tensor, part: str) -> List[Tuple]:
    """Inputs identical on every rank: (hook.prepare(x, weight), the expected
    product, the full F.linear) at each bound extend size, or at 1 and
    SLICE_MAX_TOKENS rows."""
    world = hook.group.world_size
    generator = torch.Generator(device=weight.device)
    generator.manual_seed(_SEED)
    cases = []
    for tokens in sorted(hook.table) if part == "extend" else [1, SLICE_MAX_TOKENS]:
        x = torch.randn(
            (tokens, weight.shape[1]),
            generator=generator,
            device=weight.device,
            dtype=weight.dtype,
        )
        full = F.linear(x, weight)
        if part == "extend":
            want = full
        else:
            slices = [
                _slice(x=x, weight=weight, rank=r, world=world) for r in range(world)
            ]
            want = torch.cat(slices, dim=1)
        cases.append((hook.prepare(x, weight), want, full))
    return cases


def _check_end_to_end(*, hook: SplitFc, weight: torch.Tensor) -> Tuple[bool, ...]:
    """(extend ok, slices ok, slices bitwise): the real gathers assemble the expected
    product on every rank, and the slices equal the full F.linear bit for bit."""
    group, cases = hook.group, {}
    for part in _PARTS:
        try:
            cases[part] = _end_to_end_cases(hook=hook, weight=weight, part=part)
        except Exception as exc:
            logger.warning("DFLASH split fc %s check could not prepare: %s", part, exc)
            cases[part] = None
    views = group.all_gather_object([cases[part] is not None for part in _PARTS])
    ok, exact = {}, True
    for i, part in enumerate(_PARTS):
        ok[part] = all(v[i] for v in views)
        if not ok[part]:
            continue
        # Every rank holds every buffer of the part, so every rank runs every
        # gather; a failed collective cannot be recovered from and ends startup.
        for (_, local, _, staged), _, _ in cases[part]:
            group.all_gather_into_tensor(staged, local)
        try:
            for (layout, _, out, staged), want, full in cases[part]:
                assembled = hook.finish(layout, out, staged)
                ok[part] = _same_bits(assembled, want) and ok[part]
                if part == "slices":
                    exact = _same_bits(assembled, full) and exact
        except Exception as exc:
            logger.warning("DFLASH split fc %s check failed: %s", part, exc)
            ok[part] = False
    del cases
    torch.cuda.empty_cache()
    views = group.all_gather_object([ok[part] for part in _PARTS] + [exact])
    return tuple(all(v[i] for v in views) for i in range(len(_PARTS) + 1))


def _off(reason: str) -> Tuple[None, str]:
    line = f"DFLASH split fc stays off: {reason}"
    logger.info(line)
    return None, line


@torch.no_grad()
def bind_split_fc(model) -> Tuple[Optional[SplitFc], Optional[str]]:
    """Bind the shares of ``model.fc``, or leave it replicated. Returns the hook or
    None, and the summary line (None when the switch is off). A collective over
    the TP group: every rank calls it once, after loading and before KV-cache
    sizing and CUDA graph capture."""
    if not envs.SGLANG_OPT_DFLASH_SPLIT_FC.get():
        return None, None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("DFLASH split fc must bind before CUDA capture")
    group = get_parallel().tp_group
    if group.world_size < 2:
        return _off("requires tensor parallelism")
    why, sizes = _agreed_gates(model=model, group=group)
    if why is not None:
        return _off(why)
    weight = model.fc.weight
    table = _bitwise_table(group=group, sizes=sizes, weight=weight)
    trial = SplitFc(table=table, slices=True, group=group, in_features=weight.shape[1])
    extend_ok, slices_ok, exact = _check_end_to_end(hook=trial, weight=weight)
    table = table if extend_ok else {}
    if not table and not slices_ok:
        return _off("no extend size and no slice passed the startup check")
    summary = _summary(sizes=sizes, table=table, slices=slices_ok, slices_exact=exact)
    line = f"DFLASH split fc: {summary}"
    logger.info(line)
    hook = SplitFc(
        table=table, slices=slices_ok, group=group, in_features=weight.shape[1]
    )
    return hook, line
