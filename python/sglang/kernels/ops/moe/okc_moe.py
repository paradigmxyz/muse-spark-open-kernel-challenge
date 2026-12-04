# SPDX-License-Identifier: Apache-2.0
# Derived from vjeux, alygg77 and trxphxle; see okc_moe_license.py.
# Modified 2026-11-01: one weight layout for decode/verify/prefill serving; prefill consumer (M2) on the same bank.
"""Hopper NVFP4 experts. Compile at load; cache code and stream-local scratch only."""

import hashlib
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.moe import okc_moe_status as status
from sglang.kernels.ops.moe.okc_moe_pack import _wgs_split_copy

_DISABLE_PDL = False  # Diagnostic variant changes only this switch.
_MODULES = None
_WORKSPACES = {}
_CHUNK = 384
_EMAX = _CHUNK * 8
_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
_XROWS = _EMAX + 8 * (32 + _EMAX // 32 + 8)
_GP_CHUNK = 4096
_GP_ROWS = 8 * _GP_CHUNK + 32 * 256
_GP_TILES = 8 * _GP_CHUNK // 32 + 64
# M2 capacity bound; larger inputs are split. Worst-case rows assume every route is local.
_PF_CHUNK = 16384
_PF_ROWS = 8 * _PF_CHUNK + 32 * 256
_PF_TILES = 8 * _PF_CHUNK // 32 + 64


def _build(root, name, source, functions, flags):
    cpp = (root / (name + '.h')).read_text()
    cuda = (root / (source + '.cuh')).read_text()
    tag = hashlib.sha256((cpp + cuda + repr(flags)).encode()).hexdigest()[:16]
    started = time.perf_counter()
    started_ns = time.time_ns()
    event = {"consumer": name, "cache": "unknown", "error": None}
    try:
        module = load_inline(
            name='muse_okc_' + name + '_' + tag,
            cpp_sources=cpp, cuda_sources=cuda, functions=functions,
            extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', *flags],
            verbose=False,
        )
        # Observe the loaded artifact, not private PyTorch cache internals. A new
        # artifact may have been built by this rank or a peer holding the lock.
        try:
            event["cache"] = ("artifact_reused" if Path(module.__file__).stat().st_mtime_ns < started_ns
                              else "built_or_peer_built")
        except (AttributeError, OSError, TypeError):
            pass
        return module
    except Exception as exc:
        event["error"] = type(exc).__name__
        raise
    finally:
        event["wall_s"] = round(time.perf_counter() - started, 6)
        status.BUILD_EVENTS.append(event)


def _compile(prefill=False):
    """(persistent, grouped, is_prefill). Only one grouped consumer is built: M2's, else M1's."""
    global _MODULES
    if _MODULES is not None:
        status.MODULE_REUSES += 1
        return _MODULES
    root = Path(__file__).resolve().parents[2] / 'jit' / 'csrc' / 'muse_okc'
    pdl_flags = ['-DOKC_DISABLE_PDL=1'] if _DISABLE_PDL else []
    persistent = _build(root, 'persistent', 'persistent', ['okc_run', 'okc_set_pdl', 'okc_init'], [
        '-DOKC_NW=16', '-DOKC_FAST1=0', '-DOKC_EPI4=0',
        '-DOKC_WGS=1', '-DOKC_PRMTSC=1', '-DOKC_DQ7=1',
        '-DOKC_NS=3', '-DOKC_NSF=3', *pdl_flags])
    grouped = None
    if prefill:
        try:
            grouped = _build(root, 'grouped_m2', 'grouped', ['grouped_init', 'grouped_run'],
                             ['-std=c++20', '--use_fast_math', '-DOKC_M2=1', *pdl_flags])
        except Exception as exc:
            status.M2_FALLBACK = 'grouped_m2_compile:' + type(exc).__name__
    is_prefill = grouped is not None
    if not is_prefill:
        grouped = _build(root, 'grouped', 'grouped', ['grouped_init', 'grouped_run'], ['-std=c++20', *pdl_flags])
    _MODULES = (persistent, grouped, is_prefill)
    return _MODULES


def _workspace(device, grouped, prefill=False):
    # Every use is ordered on its own current stream, including graph replays.
    # Never key by inputs or layer: 60 layers share these bounded arenas.
    key = (device.index, torch.cuda.current_stream(device).cuda_stream, grouped, prefill)
    if key not in _WORKSPACES:
        if prefill:
            # A tile's GEMM2 output replaces its own GEMM1 input, which is dead once the tile's GEMM1 items
            # are done (the consumer gates GEMM2 on that), so y aliases xt: two buffers, not three.
            xt = torch.empty((_PF_ROWS, 4096), dtype=torch.bfloat16, device=device)
            s = [xt, torch.empty((_PF_ROWS, 4096), dtype=torch.bfloat16, device=device), xt]
            for shape in ((_PF_CHUNK, 8), (_PF_CHUNK, 8), (32,),
                          (_PF_CHUNK, 8), (32,), (_PF_TILES, 4),
                          (1,), (32,), (1,), (_PF_TILES,)):
                s.append(torch.empty(shape, dtype=torch.int32, device=device))
        elif grouped:
            s = [torch.empty((_GP_ROWS, 4096), dtype=torch.bfloat16, device=device)
                 for _ in range(3)]
            for shape in ((_GP_CHUNK, 8), (_GP_CHUNK, 8), (32,),
                          (_GP_CHUNK, 8), (32,), (_GP_TILES, 4),
                          (1,), (32,), (1,), (_GP_TILES,)):
                s.append(torch.empty(shape, dtype=torch.int32, device=device))
        else:
            s = [torch.zeros(8 + 1024 + _EMAX, dtype=torch.int32, device=device),
                 torch.zeros(_EMAX + _EMAX * 4096 + _FIXF,
                             dtype=torch.float32, device=device),
                 torch.zeros((_EMAX + 2 * _XROWS) * 4096,
                             dtype=torch.bfloat16, device=device)]
        _WORKSPACES[key] = s
    return _WORKSPACES[key]


def _normal_scales(*scales):
    return all(not bool(((s.view(torch.uint8) < 8) |
                         (s.view(torch.uint8) > 126)).any()) for s in scales)


def prepare_bank(w13, sf13, gs13, w2, sf2, gs2, *, inplace=False):
    """Reorder bytes only. The original scale values and registered shapes survive."""
    device = w13.device
    modules = _compile()  # Failure leaves the original weights untouched (the first call chose the consumer).
    modules[0].okc_init(device.index)
    modules[1].grouped_init(device.index)
    rows = torch.arange(4096, device=device).reshape(-1, 8)
    rows13 = torch.stack((rows, rows + 4096), 1).reshape(-1)
    rows2 = torch.arange(4096, device=device)
    if not inplace:
        w13, sf13, w2, sf2 = (t.clone() for t in (w13, sf13, w2, sf2))
    # One expert at a time: peak packing memory is independent of layer count.
    for codes, scales, order in ((w13, sf13, rows13), (w2, sf2, rows2)):
        for expert in range(32):
            c, s = _wgs_split_copy(codes[expert], scales[expert], order)
            codes[expert].copy_(c)
            scales[expert].copy_(s)
            del c, s
    empty = torch.empty(0, dtype=torch.uint8, device=device)
    # Match Marlin's global-scale conversion; keep original FP32 parameters.
    # Its exponent adjustment is an exact power of two canceled in the decoder.
    gate_scale = gs13[:, 0] if gs13.ndim == 2 else gs13
    bank = [w13, sf13, gate_scale.to(torch.bfloat16).float(),
            w2, sf2, gs2.to(torch.bfloat16).float(), empty, empty,
            empty, empty, empty, empty, empty, empty]
    return {'w': bank, 'modules': modules[:2], 'prefill': modules[2],
            'grid': torch.cuda.get_device_properties(device).multi_processor_count}


@triton.jit
def _combine(y_ptr, rows_ptr, ids_ptr, scores_ptr, norm_ptr, out_ptr,
             H: tl.constexpr):
    t = tl.program_id(0)
    c = tl.arange(0, H)
    norm = tl.load(norm_ptr + c).to(tl.float32)
    acc = tl.zeros((H,), dtype=tl.float32)
    for slot in tl.static_range(8):
        expert = tl.load(ids_ptr + t * 8 + slot)
        if expert >= 0:
            row = tl.load(rows_ptr + t * 8 + slot).to(tl.int64)
            y = tl.load(y_ptr + row * H + c).to(tl.float32) * norm
            inv = tl.rsqrt(tl.sum(y * y, 0) / H + 1.0e-8)
            score = tl.load(scores_ptr + t * 8 + slot)
            acc += (y * inv) * score
    tl.store(out_ptr + t.to(tl.int64) * H + c, acc.to(tl.bfloat16))


def run(x, ids, scores, state, norm, local_start, pre_gain=None):
    """pre_gain: BF16 (1 + w) of the pre-expert norm when x still needs it (prefill consumer only)."""
    x = x.contiguous()
    if x.data_ptr() & 15:
        x = x.clone()
    ids = ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    scores = scores.to(torch.float32).contiguous()
    out = torch.empty_like(x)
    m = x.shape[0]
    if not m:
        return out
    # No input-dependent work precedes this call. Every route is recomputed.
    w = list(state['w'])
    w[7] = norm
    with torch.cuda.device(x.device):
        grouped = m > _CHUNK
        prefill = grouped and state.get('prefill', False)
        scratch = _workspace(x.device, grouped, prefill)
        if grouped:
            for begin in range(0, m, _PF_CHUNK if prefill else _GP_CHUNK):
                end = min(m, begin + (_PF_CHUNK if prefill else _GP_CHUNK))
                if prefill:
                    state['modules'][1].grouped_run(
                        w, scratch, x[begin:end], ids[begin:end], local_start, state['grid'],
                        pre_gain if pre_gain is not None else state['w'][6])  # empty: x is already normalized
                else:
                    state['modules'][1].grouped_run(
                        w, scratch, x[begin:end], ids[begin:end], local_start, state['grid'])
                _combine[(end - begin,)](
                    scratch[2], scratch[6], scratch[3], scores[begin:end],
                    norm, out[begin:end], 4096, num_warps=8, enable_fp_fusion=False)
        else:
            state['modules'][0].okc_run(
                w, scratch, x, ids, scores, out, local_start, 32, state['grid'])
    return out
