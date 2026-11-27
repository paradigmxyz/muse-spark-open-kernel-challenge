"""Bounded DFlash metadata precompilation before readiness.

All dimensions come from the model and captured graph buckets. Scratch is
ordinary eager storage on the current stream, released before sampling's
memory rehearsal. No graph input, KV pool or request history is changed.
"""

import logging
import time

import torch

from sglang.kernels.ops.memory.small_copy import try_small_copy
from sglang.kernels.ops.speculative.dflash import (
    _compute_dflash_accept_bonus_triton_unchecked,
)
from sglang.srt.mem_cache.allocation import assign_req_to_token_pool_func

logger = logging.getLogger(__name__)


def _precompile_copies(runner, batches):
    if runner is None or not hasattr(runner, "buffer_registry"):
        return
    slots = [
        s for s in runner.buffer_registry._slots.values()
        if s.enabled and s.copy_from_fb and s.buffer is not None
        and s.buffer.is_cuda and s.buffer.ndim == 1
    ]
    for bs, tokens in batches:
        sources = [s.buffer[:s._raw_n(bs, tokens)] for s in slots]
        if not sources or max(s.numel() for s in sources) > 8192:
            continue  # same bound as try_small_copy's ordinary fallback
        sources = [torch.zeros_like(s) for s in sources]
        destinations = [torch.empty_like(s) for s in sources]
        try_small_copy(destinations, sources)
        # A scheduler may supply a sliced request-index/length vector. Tuple
        # arguments still specialize on alignment in current Triton releases.
        for i, src in enumerate(sources):
            view = src.new_zeros(src.numel() + 1)[1:]
            try_small_copy(destinations, sources[:i] + [view] + sources[i + 1:])


@torch.inference_mode()
def precompile_metadata(worker):
    start = time.monotonic()
    model_runner = worker.model_runner
    runner = model_runner.decode_cuda_graph_runner
    if runner is None or not getattr(runner, "capture_bs", None):
        return  # ordinary first-use compilation remains available
    width = runner.captured_req_width
    batches = [(bs, bs * width) for bs in range(1, max(runner.capture_bs) + 1)]
    _precompile_copies(runner, batches)
    prefill = getattr(model_runner, "prefill_cuda_graph_runner", None)
    if prefill is not None and hasattr(prefill, "capture_num_tokens"):
        # Bucket boundaries and their preceding token count cover divisibility
        # and unit-size classes without enumerating prompt lengths.
        counts = {1}
        for n in prefill.capture_num_tokens:
            counts.update((n, max(1, n - 1)))
        _precompile_copies(prefill, [(1, n) for n in sorted(counts)])

    pool = model_runner.req_to_token_pool.req_to_token
    for bs in runner.capture_bs:
        indices = torch.zeros(bs, dtype=torch.int64, device=worker.device)
        offsets = indices.to(torch.int32)
        # Empty ranges cannot write the real request-to-token pool.
        assign_req_to_token_pool_func(indices, pool, offsets, offsets, indices, bs)

    # This fallback is outside captured tree verification and otherwise first
    # executes when a request leaves the tree path. Match its public dtypes.
    n = worker.block_size
    ids = torch.zeros((1, n), dtype=torch.int64, device=worker.device)
    lengths = torch.empty(1, dtype=torch.int32, device=worker.device)
    prefix = torch.zeros(1, dtype=torch.int64, device=worker.device)
    _compute_dflash_accept_bonus_triton_unchecked(
        ids, ids, lengths, torch.empty_like(lengths), torch.empty_like(prefix),
        torch.empty_like(ids), prefix, torch.empty_like(prefix),
    )
    precompile = getattr(model_runner.model, "precompile_read_rows", None)
    if precompile is not None:
        precompile(max(runner.capture_bs) * width)
    torch.cuda.synchronize()
    logger.info("DFlash metadata precompile completed in %.3f s", time.monotonic() - start)
