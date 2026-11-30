# Copyright 2026. Apache-2.0; see SGLang LICENSE.
# Grouped GEMM/scatter/combine adapted from jsaurabh's published prefill
# candidate332, SHA b9d8b74ea546bc259d8a09c57a28f3ce0af569ab4a04dce533f44f6c19d16b61.
# Original grouped GEMM: team vjeux, revision3fa2f6b8c529a1107581dda54cfbb0b818223437.
# Published decode8 attribution: Lee Penkman, Copyright2026, Apache-2.0.
# DQ7 loading follows the published MoE source and the lossless WGS repack.
# Changes: packed producer loads, stock BF16 global-scale boundaries, no
# duplicate pre-expert norm, effective norm weight and temporary storage reuse.
from pathlib import Path

def _read_source(name):
    return Path(__file__).with_name(name).read_text()

"""Grouped H200 prefill using the same packed allocations as decode."""

import hashlib
import torch
from torch.utils.cpp_extension import load_inline


def prepare(layer, norm):
    module = _extension()
    smem = 227 * 1024
    module.init(smem)
    storage = layer._official_packed_storage
    return dict(
        module=module,
        a=storage["a"],
        b=storage["b"],
        # Marlin's registered BF16 globals include a2^119 exponent
        # shift. Undo it exactly, as the selected packed helper does.
        ga=layer.w13_weight_scale_2.float() * 2.0**-119,
        gb=layer.w2_weight_scale_2.float() * 2.0**-119,
        norm=layer._post_expert_norm_weight,
        offset=layer.local_expert_offset,
        smem=smem,
    )


def run(state, x, scores, ids, grids=(8, 16)):
    m, device = x.shape[0], x.device
    mod = state["module"]
    ids = ids.to(torch.int32).contiguous()
    scores = scores.float().contiguous()
    lid, pos = torch.empty_like(ids), torch.empty_like(ids)
    counts = torch.zeros(32, device=device, dtype=torch.int32)
    off, rows = torch.empty_like(counts), torch.empty_like(counts)
    tiles = torch.empty((m * 8 // 32 + 64, 4), device=device, dtype=torch.int32)
    nt = torch.empty(1, device=device, dtype=torch.int32)
    rr = torch.empty_like(ids)
    # The second GEMM can overwrite the first GEMM's input after it completes.
    xt = torch.empty((m * 8 + 32 * 256, 4096), device=device, dtype=torch.bfloat16)
    inter = torch.empty_like(xt)
    out = torch.empty_like(x)
    mod.route(ids, lid, pos, counts, state["offset"])
    mod.gather(x, lid, pos, counts, xt, rr, off, tiles, nt, rows)
    mod.gemm(state["a"], xt, tiles, nt, state["ga"], inter, 64, grids[0], True, m < 2048, state["smem"])
    mod.gemm(state["b"], inter, tiles, nt, state["gb"], xt, 32, grids[1], False, m < 2048, state["smem"])
    mod.combine(xt, rr, lid, scores, state["norm"], out)
    return out


_EXT = None


def _extension():
    global _EXT
    if _EXT is not None:
        return _EXT
    cuda, cpp = _CUDA_SOURCE, _CPP_SOURCE
    digest = hashlib.sha256((cuda + cpp).encode()).hexdigest()[:16]
    module = load_inline(
        name="okc_grouped_stage_switch_" + digest,
        cpp_sources=cpp,
        cuda_sources=cuda,
        functions=["init", "route", "gather", "gemm", "combine"],
        extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-std=c++20', '--use_fast_math'],
        extra_cflags=["-O3"],
    )
    _EXT = module
    return module


_CUDA_SOURCE = (
    _read_source('muse_official_moe_prefill_0.cu')
)

_CPP_SOURCE = (
    _read_source('muse_official_moe_prefill_1.cu')
)
