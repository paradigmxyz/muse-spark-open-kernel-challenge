"""SM90 EP decode MoE for NVFP4 Marlin-repacked experts (<= 2048 routes), see fp4_moe_decode.cuh."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_COUNTERS: dict[int, torch.Tensor] = {}


@cache_once
def _module():
    return load_jit(
        "fp4_moe_decode",
        cuda_files=["muse_spark/fp4_moe_decode.cuh"],
        cuda_wrappers=[("run", "sglang::fp4_moe_decode::Fp4MoeDecode::run")],
    )


def fp4_moe_decode_ready(device: torch.device) -> bool:
    """Whether the device's self-resetting counters exist; allocates them outside graph capture."""
    if device.index not in _COUNTERS and not torch.cuda.is_current_stream_capturing():
        _COUNTERS[device.index] = torch.zeros(4, dtype=torch.int32, device=device)
    return device.index in _COUNTERS


def fp4_moe_decode(x, local_topk_ids, w13, w2) -> torch.Tensor:
    """[M, topk, 4096] outputs of the local routes (id -1: row not written), <= 64 local experts.
    w13 / w2: Marlin (qweight, scales, global scale). Needs fp4_moe_decode_ready(x.device)."""
    m, topk = local_topk_ids.shape
    ids = local_topk_ids.reshape(-1)
    act, out = (x.new_empty((ids.numel(), 4096)) for _ in range(2))
    cnt, grid = _COUNTERS[x.device.index], torch.cuda.get_device_properties(x.device).multi_processor_count
    _module().run(x, ids, *w13, act, cnt, 0, topk, grid)
    _module().run(act, ids, *w2, out, cnt, 1, topk, grid)
    return out.view(m, topk, -1)
