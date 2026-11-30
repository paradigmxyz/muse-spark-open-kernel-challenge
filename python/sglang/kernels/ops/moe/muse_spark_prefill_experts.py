"""Routed NVFP4 experts of Muse Spark for prompt-sized batches on SM90.

Runs the Marlin GEMM1, SwiGLU, Marlin GEMM2 chain as one persistent grouped kernel
(``muse_spark/prefill_experts.cuh``). Before each call's kernel, this rank's experts are
rewritten from Marlin's bank into the kernel's weight blocks, so Marlin keeps its own
tensors and still serves every other batch size.

Supported shape only: hidden = intermediate = 4096, 32 local experts, top-8 routing,
BF16 activations. Memory: the weight blocks take 864 MiB per GPU. ``allocate`` reserves
them at load time, before the KV cache is sized, for the layers that use the kernel;
``release`` frees them once no layer on that GPU does. A layer that hands ``allocate``
its bank has its rewrites run one layer ahead on a side stream (``_Rewrites``).
"""

from __future__ import annotations

import logging
import weakref
from typing import TYPE_CHECKING, Callable, Hashable, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# The shapes the kernel is built for; its launchers check them.
HIDDEN = 4096
INTERMEDIATE = 4096
LOCAL_EXPERTS = 32
TOP_K = 8
_KS, _WBLK = 64, 4608
_TILE_SLACK = 64
_PAD_ROWS_PER_EXPERT = 256
# Remainder tiles of 160 and 192 rows as well, from this many tokens (tuned on H200).
_FINE_MIN_TOKENS = 2048
# nvfp4_marlin_process_global_scale stores BF16 global scales times 2^119.
_GLOBAL_SCALE_UNBIAS = 2.0**-119
# The kernel decodes a block scale exactly only if it is a positive normal E4M3 value.
_MIN_NORMAL_E4M3 = 0x08

# One layer's weight blocks, 864 MiB per GPU, reused by every layer: one GPU runs its
# layers one after another on one stream. _HOLDERS: the layers using them, per GPU.
_BLOCKS: dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
_HOLDERS: dict[torch.device, set] = {}

# A layer's Marlin bank as a rewrite reads it: gate/up codes and block scales, down
# codes and block scales, and whether the words are in scatter_marlin_words order.
Bank = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]


class _Rewrites:
    """One GPU's chain and the side stream its rewrites of the blocks run on.

    Every rewrite of a chain layer's call runs on ``stream``, in issue order, and the
    experts kernel (on the caller's stream) is the blocks' only reader. Before a rewrite
    the side stream waits for the caller's stream, so the rewrite starts after every
    experts kernel issued before it; before an experts kernel the caller's stream waits
    for the side stream, so the kernel starts after the rewrite it reads. Both waits are
    ``Stream.wait_stream``, which SGLang's breakable CUDA graph tracks: a rewrite forked
    in a segment is joined at the segment's end, and a later wait for a stream that has
    left the capture is dropped, since that segment ran first. A plain capture gets no
    side rewrite and no wait on the side stream (CUDA rejects a wait on work outside the
    capture).

    After its finalize, a chain layer's call starts the next chain layer's rewrite,
    which then overlaps that layer's collectives, projections and attention (in a
    breakable graph, the work before its attention). The next call takes it only if it
    is the layer it was started for, on the same tensors, in the same capture state;
    otherwise it rewrites again. Within a forward every chain layer runs the kernel or
    none does (only the batch decides), so the next call is that layer. A call by any
    other layer means one was skipped: rewrites ahead stop for good, with a warning.
    """

    def __init__(self, device: torch.device) -> None:
        self.stream = torch.cuda.Stream(device)
        # Holders in first allocation order (layer order), kept across release.
        self.order: list[Hashable] = []
        # The chain: each holder's weakly held bank getter.
        self.banks: dict[Hashable, weakref.WeakMethod] = {}
        # The rewrite started ahead: (holder, bank, issued under capture).
        self.ahead: Optional[Tuple[Hashable, Bank, bool]] = None
        self.stopped = False
        self._next: dict[Hashable, Optional[Hashable]] = {}

    def register(self, holder: Hashable, bank: Optional[Callable[[], Bank]]) -> None:
        self.ahead = None
        self._next.clear()
        if bank is None:
            self.banks.pop(holder, None)
            return
        if holder not in self.order:
            self.order.append(holder)
        self.banks[holder] = weakref.WeakMethod(bank)

    def next_in_chain(self, holder: Hashable) -> Optional[Tuple[Hashable, Bank]]:
        if holder not in self._next:
            later = self.order[self.order.index(holder) + 1 :]
            self._next[holder] = next((h for h in later if h in self.banks), None)
        nxt = self._next[holder]
        getter = None if nxt is None else self.banks[nxt]()
        return None if getter is None else (nxt, getter())

    def issue(
        self,
        *,
        main: torch.cuda.Stream,
        holder: Optional[Hashable],
        bank: Bank,
        rewrite: Callable[[Bank], None],
    ) -> bool:
        """Issue this call's rewrite on the side stream (True; the caller joins before
        its experts kernel), or order the caller after the side stream (False; the
        caller rewrites in line)."""
        capturing = torch.cuda.is_current_stream_capturing()
        can_fork = not capturing or _breakable_capture(main)
        if holder not in self.banks or self.stopped or not can_fork:
            self._drain(main=main, can_wait=can_fork)
            return False
        if not self._take(holder=holder, bank=bank, capturing=capturing):
            self._fork(main=main, bank=bank, rewrite=rewrite)
        return True

    def join(self, *, main: torch.cuda.Stream) -> None:
        main.wait_stream(self.stream)

    def start_next(
        self,
        *,
        main: torch.cuda.Stream,
        holder: Hashable,
        rewrite: Callable[[Bank], None],
    ) -> None:
        nxt = None if self.stopped else self.next_in_chain(holder)
        if nxt is None:
            return
        self._fork(main=main, bank=nxt[1], rewrite=rewrite)
        self.ahead = (nxt[0], nxt[1], torch.cuda.is_current_stream_capturing())

    def _fork(
        self, *, main: torch.cuda.Stream, bank: Bank, rewrite: Callable[[Bank], None]
    ) -> None:
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            rewrite(bank)

    def _drain(self, *, main: torch.cuda.Stream, can_wait: bool) -> None:
        self.ahead = None
        if can_wait:
            main.wait_stream(self.stream)

    def _take(self, *, holder: Hashable, bank: Bank, capturing: bool) -> bool:
        ahead, self.ahead = self.ahead, None
        if ahead is None:
            return False
        if ahead[0] != holder:
            self.stopped = True
            logger.warning(
                "Muse Spark prompt expert kernel: a chain layer did not run after the "
                "layer before it; bank rewrites run in line from now on."
            )
            return False
        return ahead[2] == capturing and _same_bank(ahead[1], bank)


# Per GPU, created by the first allocate that hands over a bank.
_REWRITES: dict[torch.device, _Rewrites] = {}


def _same_bank(a: Bank, b: Bank) -> bool:
    return a[4] == b[4] and all(x is y for x, y in zip(a[:4], b[:4]))


def _breakable_capture(main: torch.cuda.Stream) -> bool:
    """Whether a breakable CUDA graph is capturing on ``main``."""
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        breakable_cuda_graph,
        is_in_breakable_cuda_graph,
    )

    capture_stream = breakable_cuda_graph.get_current_stream()
    return is_in_breakable_cuda_graph() and capture_stream.stream_id == main.stream_id


def _device_key(device: torch.device) -> torch.device:
    """``cuda`` and ``cuda:N`` are one GPU: key per-GPU state by the explicit index."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_prefill_experts",
        cuda_files=["muse_spark/prefill_experts.cuh"],
        cuda_wrappers=[
            ("convert", "muse_spark_prefill_convert"),
            ("gather", "muse_spark_prefill_gather"),
            ("experts", "muse_spark_prefill_experts"),
        ],
    )


@cache_once
def marlin_scale_lut() -> torch.Tensor:
    """Marlin's stored scale byte -> E4M3 byte.

    0 where no non-negative E4M3 scale lands.
    """
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        nvfp4_marlin_process_scales,
    )

    e4m3 = torch.arange(0x7F, dtype=torch.uint8)  # 0x7F is NaN
    # Four equal values per group make nvfp4_marlin_process_scales' [0, 2, 1, 3]
    # shuffle a no-op.
    scales = e4m3.view(torch.float8_e4m3fn).to(torch.bfloat16).repeat_interleave(4)
    marlin = nvfp4_marlin_process_scales(scales.view(1, -1)).view(torch.uint8)[0, ::4]
    lut = torch.zeros(256, dtype=torch.uint8)
    lut[marlin.long()] = e4m3
    return lut


def _device_lut(device: torch.device) -> torch.Tensor:
    return _lut_on(_device_key(device))


@cache_once
def _lut_on(device: torch.device) -> torch.Tensor:
    return marlin_scale_lut().to(device)


@torch.no_grad()
def bank_supported(*, w13_scale: torch.Tensor, w2_scale: torch.Tensor) -> bool:
    """Whether every block scale of the local experts is a positive normal E4M3 value.

    Counts the scale bytes per expert (a 256-bin histogram), so no index tensor the size
    of the bank is built.
    """
    exact = (marlin_scale_lut() >= _MIN_NORMAL_E4M3).to(w13_scale.device)
    for scales in (w13_scale, w2_scale):
        for expert in scales[:LOCAL_EXPERTS]:
            present = (
                torch.bincount(expert.reshape(-1).view(torch.uint8), minlength=256) > 0
            )
            if bool((present & ~exact).any()):
                return False
    return True


def allocate(
    device: torch.device,
    holder: Hashable,
    bank: Optional[Callable[[], Bank]] = None,
) -> None:
    """Compile the kernels; reserve ``device``'s weight blocks for layer ``holder``.

    Runs at load time, before the KV cache is sized: a first compile or allocation
    inside a forward pass could trip the watchdog. ``bank``, a bound method held
    weakly, puts ``holder`` in the GPU's chain: it returns the layer's bank as it is.
    """
    key = _device_key(device)
    _jit_module()
    _device_lut(key)
    if key not in _BLOCKS:
        _BLOCKS[key] = (
            torch.empty((LOCAL_EXPERTS, 64, _KS, _WBLK), dtype=torch.uint8, device=key),
            torch.empty((LOCAL_EXPERTS, 32, _KS, _WBLK), dtype=torch.uint8, device=key),
        )
    _HOLDERS.setdefault(key, set()).add(holder)
    if bank is not None and key not in _REWRITES:
        _REWRITES[key] = _Rewrites(key)
        logger.info(
            "Muse Spark prompt expert kernel: bank rewrites run on a side stream, one "
            "chain layer ahead (%s).",
            key,
        )
    if key in _REWRITES:
        _REWRITES[key].register(holder, bank)


def release(device: torch.device, holder: Hashable) -> None:
    """Drop ``holder``'s claim; the blocks are freed with the last claim."""
    key = _device_key(device)
    holders = _HOLDERS.get(key)
    if holders is None:
        return
    holders.discard(holder)
    rewrites = _REWRITES.get(key)
    if rewrites is not None:
        rewrites.register(holder, None)
    if not holders:
        del _HOLDERS[key]
        if rewrites is not None:
            # Side rewrites still writing the blocks finish before they are freed.
            torch.cuda.current_stream(key).wait_stream(rewrites.stream)
        _BLOCKS.pop(key, None)


def local_routes(
    topk_ids: torch.Tensor, local_expert_offset: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Local expert per route, the route's rank among that expert's routes, counts.

    A route to an expert off this rank gets local expert -1.
    """
    lid = topk_ids.to(torch.int32) - local_expert_offset
    local = (lid >= 0) & (lid < LOCAL_EXPERTS)
    lid = torch.where(local, lid, -1)
    key = torch.where(local, lid, LOCAL_EXPERTS).flatten().long()
    order = torch.argsort(key, stable=True)
    # scatter_add_ rather than bincount: bincount reads its length on the host, a
    # sync per layer.
    counts = torch.zeros(LOCAL_EXPERTS + 1, dtype=torch.long, device=key.device)
    counts.scatter_add_(0, key, torch.ones_like(key))
    starts = torch.cumsum(counts, 0) - counts
    pos = torch.empty_like(key)
    pos[order] = torch.arange(key.numel(), device=key.device) - starts[key[order]]
    return (
        lid.contiguous(),
        pos.view(lid.shape).to(torch.int32),
        counts[:LOCAL_EXPERTS].to(torch.int32),
    )


def _unbiased(global_scale: torch.Tensor) -> torch.Tensor:
    # Read live on every call, so in-place weight updates are picked up (32 values).
    return (global_scale[:LOCAL_EXPERTS].float() * _GLOBAL_SCALE_UNBIAS).contiguous()


def _gather(
    module: Module,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    local_expert_offset: int,
) -> Tuple[torch.Tensor, ...]:
    """Plan the token tiles and copy this rank's routed rows into tile order.

    Returns the rows (``xt``), each route's row (``rrow``), the tiles and their count,
    and the experts kernel's zeroed work queue.
    """
    device = hidden_states.device
    num_tokens = hidden_states.shape[0]
    lid, pos, counts = local_routes(topk_ids, local_expert_offset)
    max_rows = num_tokens * TOP_K + LOCAL_EXPERTS * _PAD_ROWS_PER_EXPERT
    max_tiles = num_tokens * TOP_K // 32 + _TILE_SLACK
    xt = torch.empty((max_rows, HIDDEN), dtype=torch.bfloat16, device=device)
    rrow = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device=device)
    ntiles = torch.empty((1,), dtype=torch.int32, device=device)
    tiles = torch.empty((max_tiles, 4), dtype=torch.int32, device=device)
    work = torch.zeros((1 + max_tiles,), dtype=torch.int32, device=device)
    module.gather(
        hidden_states.contiguous(),
        lid,
        pos,
        counts,
        xt,
        rrow,
        tiles,
        ntiles,
        int(num_tokens >= _FINE_MIN_TOKENS),
    )
    return xt, rrow, tiles, ntiles, work


def prefill_experts(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    local_expert_offset: int,
    norm_weight: torch.Tensor,
    eps: float,
    weight_first: bool,
    scattered_words: bool = False,
    holder: Optional[Hashable] = None,
) -> torch.Tensor:
    """``[T, 4096]`` BF16: post-expert-normed, route-weighted sum over local experts.

    Takes the layer's Marlin NVFP4 tensors as they are now (codes, block scales and
    global scales are all read in this forward). ``allocate`` must have run for this
    GPU. ``scattered_words``: the codes are in ``scatter_marlin_words`` order (the
    decode expert kernel's bank). ``holder``: the calling chain layer, which takes the
    rewrite started ahead for it and starts the next layer's; None rewrites in line.
    """
    module = _jit_module()
    key = _device_key(hidden_states.device)
    w13, w2 = _BLOCKS[key]
    lut = _device_lut(key)

    def rewrite(source: Bank) -> None:
        module.convert(*source[:4], lut, w13, w2, int(source[4]))

    bank = (w13_weight, w13_scale, w2_weight, w2_scale, bool(scattered_words))
    rewrites = _REWRITES.get(key)
    main = None if rewrites is None else torch.cuda.current_stream(hidden_states.device)
    side = rewrites is not None and rewrites.issue(
        main=main, holder=holder, bank=bank, rewrite=rewrite
    )
    if not side:
        rewrite(bank)
    xt, rrow, tiles, ntiles, work = _gather(
        module, hidden_states, topk_ids, local_expert_offset
    )
    # GEMM2 writes a token tile's rows only after every GEMM1 n-tile of that tile has
    # read them, so y can reuse xt's bytes (1.1 GB less at 16K tokens).
    y = xt
    if side:
        rewrites.join(main=main)
    module.experts(
        w13,
        w2,
        xt,
        torch.empty_like(xt),
        y,
        tiles,
        ntiles,
        _unbiased(w13_global_scale),
        _unbiased(w2_global_scale),
        work,
    )
    out = fused_post_expert_norm_weighted_sum(
        y,
        topk_scores,
        norm_weight=norm_weight,
        eps=eps,
        weight_first=weight_first,
        slot_rows=rrow,
    )
    if side:
        rewrites.start_next(main=main, holder=holder, rewrite=rewrite)
    return out
