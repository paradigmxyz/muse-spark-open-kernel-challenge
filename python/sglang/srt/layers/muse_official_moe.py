# Copyright 2026. Apache-2.0; see the SGLang LICENSE.
# WGS compute adapted from vjeux/okc-2026, source blob
# b2a2a9d48cf2ab04a1426d0229058d595a766853, via jsaurabh's accepted
# MoE submission b803b884ca264c7d. Canonical Marlin layout: Marlin.2024
# Elias Frantar / Neural Magic, Apache-2.0, from SGLang a55ab7d5.
# Changes: canonical weight TMA staging, direct fragment decode, effective
# norm binding, graph-compatible temporary scratch and serving eligibility.
from pathlib import Path

def _read_source(name):
    return Path(__file__).with_name(name).read_text()

import hashlib

import torch
import triton as tr
import triton.language as tl
from torch.utils.cpp_extension import load_inline
from sglang.srt.layers import muse_official_moe_repack as _repack
from sglang.srt.layers import muse_official_moe_prefill as _prefill
from sglang.srt.runtime_context import get_parallel

_SOURCE = (
    _read_source('muse_official_moe_0.cu')
)
_CPP = (
    "\n#include <torch/extension.h>\nvoid okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tens"
    "or> scratch, torch::Tensor x, torch::Tensor ids,\n             torch::Tensor tw, torch::Tensor ou"
    "t, int64_t lo, int64_t nloc, int64_t grid);\nvoid okc_set_pdl(int64_t on);\n\ntorch::Tensor okc_map"
    "s(std::vector<torch::Tensor> w);"
)

_EXT = None
_TINY_EXT = None
_EMAX = 384 * 8
_DONEAS = 136 * 16
_XROWS = _EMAX + 8 * (32 + _EMAX // 32 + 8)
_PARAM_NAMES = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_scale_2",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_scale_2",
    "_post_expert_norm_weight",
)


def _build_wgs_extension(prefix, extra_flags=()):
    admitted = {
        "muse_official_moe_": (),
        "muse_official_moe_medium_": (
            "-DOKC_MMAX=1024", "-DOKC_WGSNX=2", "-DOKC_WGSCTRLJ=256", "-DOKC_MEDIUM_NORM=1",
        ),
    }
    if prefix not in admitted or tuple(extra_flags) != admitted[prefix]:
        raise ValueError("Only production default and medium WGS builds are supported")
    flags = [
        "-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1",
        "-DOKC_WGSFINSS=1", "-DOKC_PRMTSC=1", "-DOKC_DQ7=1", "-DOKC_NS=3",
        "-DOKC_FNST=4", "-DOKC_NSF=3",
    ]
    return load_inline(
        prefix + hashlib.sha256(_SOURCE.encode()).hexdigest()[:16],
        cpp_sources=_CPP, cuda_sources=_SOURCE,
        functions=["okc_run", "okc_set_pdl", "okc_maps"],
        extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo', *flags, *extra_flags],
    )


def _extension():
    global _EXT
    if _EXT is None:
        _EXT = _build_wgs_extension("muse_official_moe_")
    return _EXT


_MEDIUM_EXT = None
_MEDIUM_INIT_READY = set()


def _medium_extension():
    global _MEDIUM_EXT
    if _MEDIUM_EXT is None:
        _MEDIUM_EXT = _build_wgs_extension(
            "muse_official_moe_medium_",
            ["-DOKC_MMAX=1024", "-DOKC_WGSNX=2", "-DOKC_WGSCTRLJ=256", "-DOKC_MEDIUM_NORM=1"],
        )
    return _MEDIUM_EXT


def _tiny_extension():
    global _TINY_EXT
    if _TINY_EXT is None:
        _TINY_EXT = load_inline(
            "muse_moe_native_skinny_" + hashlib.sha256(_SOURCE.encode()).hexdigest()[:16],
            cpp_sources=_CPP,cuda_sources=_SOURCE,
            functions=["okc_run","okc_set_pdl","okc_maps"],
            extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo",*[
                '-DOKC_NW=8',
                '-DOKC_FAST1=2',
                '-DOKC_EPI4=0',
                '-DOKC_WGS=0',
                '-DOKC_TINY=1',
                '-DOKC_SPLIT=1',
                '-DOKC_CPF=0',
                '-DOKC_NACC=4',
                '-DOKC_UWARP=0',
                '-DOKC_WS=1',
                '-DOKC_WSB=1',
                '-DOKC_WSBL=2',
                '-DOKC_WSBLK=2',
                '-DOKC_FINPF=1',
                '-DOKC_WGSFINSS=1',
                '-DOKC_PRMTSC=1',
                '-DOKC_DQ7=1',
                '-DOKC_NS=3',
                '-DOKC_FNST=4',
                '-DOKC_NSF=3',
                '-DOKC_SKINNY_VIEW=1',
            ]],
        )
    return _TINY_EXT


def _version(t):
    # Effective norm buffers can be inference tensors without a version counter.
    try:
        return t._version
    except RuntimeError:
        return None


def _key(layer):
    return tuple(
        (t.data_ptr(), _version(t), tuple(t.shape), t.dtype, t.device)
        for t in (getattr(layer, n) for n in _PARAM_NAMES)
    ) + (layer.local_expert_offset,)


def _input_eligible(layer, x, scores, ids):
    return (
        layer.use_marlin
        and get_parallel().moe_tp_size == 1
        and layer._sm_major == 9
        and layer.hidden_size == 4096
        and layer.intermediate_size_per_partition == 4096
        and layer.num_local_experts == 32
        and layer.global_num_experts == 256
        and layer.top_k == 8
        and 0 <= layer.local_expert_offset <= 224
        and layer.local_expert_offset % 32 == 0
        and x.ndim == 2
        and x.shape[1] == 4096
        and x.shape[0] >= 1
        and x.is_cuda
        and x.device == layer.w13_weight.device
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and ids.shape == (x.shape[0], 8)
        and scores.shape == ids.shape
        and ids.device == x.device
        and scores.device == x.device
        and ids.dtype in (torch.int32, torch.int64)
    )


def _eligible(layer, x, scores, ids):
    return (
        _input_eligible(layer, x, scores, ids)
        and layer._post_expert_norm_weight_first
        and layer._post_expert_norm_eps == 1e-8
        and layer._post_expert_norm_weight is not None
    )


# Normalization arithmetic adapted from the published decoder's
# _rms_norm_local_ids_kernel (SHA b3b393a82018d7cab58d971968289b0cecd22e3403a43569740867e8ebffdc48).
# The published source retains the Apache-2.0 attribution above. Here routing
# stays with SGLang; only the row-wise pre-expert RMSNorm is used.
@tr.jit
def _pre_expert_rms_kernel(X, W, Y, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 4096)
    x = tl.load(X + row * 4096 + col).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / 4096.0 + EPS)
    w = tl.load(W + col).to(tl.float32)
    tl.store(Y + row * 4096 + col, (x * rstd * w).to(tl.bfloat16))


def try_pre_expert_norm(x, norm):
    if (
        not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2
        or x.shape[1] != 4096 or not 1 <= x.shape[0] <= 256
        or not x.is_contiguous() or torch.is_grad_enabled()
        or torch.cuda.get_device_capability(x.device) != (9, 0)
    ):
        return None
    weight = norm._get_effective_weight()
    if (
        weight is None or weight.shape != (4096,) or not weight.is_contiguous()
        or weight.device != x.device or weight.dtype != torch.bfloat16
    ):
        return None
    out = torch.empty_like(x)
    _pre_expert_rms_kernel[x.shape[0],](x, weight, out, EPS=norm.eps, num_warps=4, enable_fp_fusion=False)
    return out


@tr.jit
def _owned_metadata_init(CTRL, DONEAS, CTRL_N: tl.constexpr, DONEAS_N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(CTRL + i, 0, i < CTRL_N)
    # Whole WGS K units need only the live per-job completion counters.
    tl.store(DONEAS + i, 0., i < DONEAS_N)


@tr.jit
def _skinny_scratch_init(CTRL, SUMS, CTRL_N: tl.constexpr, SUMS_N: tl.constexpr, BLOCK: tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    tl.store(CTRL+i,0,i<CTRL_N)
    tl.store(SUMS+i,0,i<SUMS_N)



_INIT_READY = set()


def _init_scratch(ctrl, doneas, tokens, grid):
    count = max(8 + 1024 + _EMAX, _DONEAS)
    _owned_metadata_init[tr.cdiv(count, 256),](ctrl, doneas, 8 + 1024 + _EMAX, _DONEAS, 256, num_warps=4)


def _warm_scratch_init(device, grid):
    key = (device.index, grid)
    if key not in _INIT_READY:
        # Compile and load every shape variant before CUDA graph capture.
        # These temporary buffers are discarded, never reused by timed calls.
        ctrl = torch.empty(8 + 1024 + _EMAX, device=device, dtype=torch.int32)
        fix = torch.empty(max(_DONEAS, _EMAX), device=device, dtype=torch.float32)
        for tokens in (1, 2, 4, 8):
            _init_scratch(ctrl, fix, tokens, grid)
        _skinny_scratch_init[(tr.cdiv(8+1024+_EMAX,256),)](ctrl,fix,8+1024+_EMAX,_EMAX,256,num_warps=4)
        _INIT_READY.add(key)


def _new_scratch(device, tokens=384, grid=160, skinny=False):
    # Call-local temporaries can reuse the graph allocator's storage across
    # layers. No per-layer activation/scratch bank remains in the prepared state.
    ctrl = torch.empty(8 + 1024 + _EMAX, device=device, dtype=torch.int32)
    fixoff = _EMAX + _EMAX * 4096
    buf = torch.empty(fixoff + (0 if skinny else _DONEAS), device=device, dtype=torch.float32)
    # Tiny retains its legacy intermediate; WGS owns just xA/xB and doneAs.
    # Every live completion/control value is initialized for this invocation.
    if skinny:
        _skinny_scratch_init[(tr.cdiv(8+1024+_EMAX,256),)](ctrl,buf,8+1024+_EMAX,_EMAX,256,num_warps=4)
    else:
        _init_scratch(ctrl, buf[fixoff:], tokens, grid)
    inter = torch.empty((_EMAX if skinny else 2 * _XROWS) * 4096, device=device, dtype=torch.bfloat16)
    return [ctrl, buf, inter]


def _new_medium_scratch(device):
    emax, jmax = 8192, 168
    doneas = 256 * 16
    ctrl_n = 8 + 1024 + emax
    ctrl = torch.empty(ctrl_n, device=device, dtype=torch.int32)
    fixoff = emax + emax * 4096
    buf = torch.empty(fixoff + doneas, device=device, dtype=torch.float32)
    _owned_metadata_init[(tr.cdiv(max(ctrl_n, doneas), 256),)](
        ctrl, buf[fixoff:], ctrl_n, doneas, 256, num_warps=4,
    )
    xrows = emax + 8 * jmax
    inter = torch.empty(2 * xrows * 4096, device=device, dtype=torch.bfloat16)
    return [ctrl, buf, inter]


def _warm_medium_scratch_init(device):
    if device.index not in _MEDIUM_INIT_READY:
        _new_medium_scratch(device)
        _MEDIUM_INIT_READY.add(device.index)


def _run_medium(state, x, scores, ids):
    index = ids.to(torch.int32).contiguous()
    if index.data_ptr() & 15:
        index = index.clone()
    out = torch.empty_like(x)
    state["medium_ext"].okc_run(
        state["w"], _new_medium_scratch(x.device), x, index,
        scores.float().contiguous(), out, state["lo"], 32, state["grid"],
    )
    return out


# Replacement storage is weight-only. The four registered parameter objects,
# names, shapes and dtypes are retained; their two byte storages change layout.
_PACKED_PARAMETERS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")


def _storage_signature(layer):
    return tuple(((getattr(layer, name).data_ptr(), _version(getattr(layer, name))) for name in _PACKED_PARAMETERS))


def _storage(layer):
    storage = getattr(layer, "_official_packed_storage", None)
    if storage is not None and _storage_signature(layer) != storage["signature"]:
        raise RuntimeError('Packed expert parameters changed; restore the layer before replacing weights')
    return storage


def _bind_packed(layer, a, b):
    for code_name, scale_name, packed in (('w13_weight', 'w13_weight_scale', a), ('w2_weight', 'w2_weight_scale', b)):
        code, scale = getattr(layer, code_name), getattr(layer, scale_name)
        size = code.numel() * code.element_size()
        code.data = packed[:size].view(code.dtype).view(code.shape)
        scale.data = packed[size:].view(scale.dtype).view(scale.shape)
    storage = dict(a=a, b=b, signature=_storage_signature(layer))
    layer._official_packed_storage = storage
    return storage


def get_canonical_weights(layer):
    """Call-local inverse for stock paths that do not support packed compute."""
    storage = _storage(layer)
    if storage is None:
        return None
    a, sa = _repack.unpack(storage["a"], 32, 8192, False)
    b, sb = _repack.unpack(storage["b"], 32, 4096, True)
    return a, sa, b, sb


def restore_layer(layer):
    """Restore canonical storage before an explicit weight/device replacement."""
    if _storage(layer) is None:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Restore expert storage outside CUDA graph capture")
    canonical = get_canonical_weights(layer)
    torch.cuda.synchronize(layer.w13_weight.device)
    for name, value in zip(_PACKED_PARAMETERS, canonical):
        getattr(layer, name).data = value
    layer._official_packed_storage = None
    layer._official_moe_entry = None


def _prepare(layer):
    tensors = [getattr(layer, n) for n in _PARAM_NAMES]
    w1, s1, g1, w2, s2, g2, norm = tensors
    if (
        tuple(w1.shape) != (32, 256, 16384)
        or tuple(w2.shape) != (32, 256, 8192)
        or tuple(s1.shape) != (32, 256, 8192)
        or tuple(s2.shape) != (32, 256, 4096)
        or g1.numel() != 32
        or g2.numel() != 32
        or norm.shape != (4096,)
        or w1.dtype != torch.int32
        or w2.dtype != torch.int32
        or s1.dtype != torch.float8_e4m3fn
        or s2.dtype != torch.float8_e4m3fn
        or g1.dtype != torch.bfloat16
        or g2.dtype != torch.bfloat16
        or norm.dtype != torch.bfloat16
        or not all(t.is_cuda and t.device == w1.device and t.is_contiguous() for t in tensors)
        or torch.cuda.get_device_capability(w1.device) != (9, 0)
        or "H200" not in torch.cuda.get_device_name(w1.device)
    ):
        return None
    grid = torch.cuda.get_device_properties(w1.device).multi_processor_count
    if grid >= 160:
        return None
    _warm_scratch_init(w1.device, grid)
    ext = _extension()
    storage = _storage(layer)
    if storage is None:
        # Validate only the original canonical scale encoding, before changing
        # either storage. Both packs and inverse kernels must be ready first.
        for sf in (s1, s2):
            bits = sf.view(torch.uint8)
            if not bool(((bits >= 128) & (bits <= 246)).all()):
                return None
        # Keep both banks in one allocation. Separate banks can split a freed
        # canonical weight block and pin its unused tail for the model's life.
        a_bytes = w1.numel() * w1.element_size() + s1.numel()
        b_bytes = w2.numel() * w2.element_size() + s2.numel()
        packed = torch.empty(a_bytes + b_bytes, device=w1.device, dtype=torch.uint8)
        a = _repack.pack(w1, s1, False, out=packed[:a_bytes])
        b = _repack.pack(w2, s2, True, out=packed[a_bytes:])
        _repack.warmup_inverse(a, w1, s1, False)
        _repack.warmup_inverse(b, w2, s2, True)
        torch.cuda.synchronize(w1.device)
        storage = _bind_packed(layer, a, b)
    a, b = storage["a"], storage["b"]
    dummy = torch.empty(1, device=w1.device, dtype=torch.int32)
    maps = torch.zeros((4, 128), device="cpu", dtype=torch.uint8)
    w = [
        layer.w13_weight,
        layer.w13_weight_scale,
        g1.float() * (2.0**-119),
        layer.w2_weight,
        layer.w2_weight_scale,
        g2.float() * (2.0**-119),
        dummy,
        norm,
        a,
        b,
        a,
        b,
        a,
        b,
        maps,
    ]
    tiny_ext = _tiny_extension()
    tiny_w = list(w)
    tiny_w[14] = tiny_ext.okc_maps([a,b])
    medium_ext = _medium_extension()
    _warm_medium_scratch_init(w1.device)
    return dict(w=w,ext=ext,lo=layer.local_expert_offset,grid=grid,
                tiny_ext=tiny_ext,tiny_w=tiny_w,medium_ext=medium_ext)


@torch.no_grad()
def prepare_weights(layer):
    """Prepare supported static expert weights before activation warmup."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    weight = getattr(layer, "w13_weight", None)
    norm = getattr(layer, "post_expert_norm", None)
    if (
        not getattr(layer, "use_marlin", False)
        or get_parallel().moe_tp_size != 1
        or weight is None or not weight.is_cuda
        or not isinstance(norm, MuseSpark1xRMSNormWithInputScale)
        or norm.eps != 1e-8
        or torch.cuda.get_device_capability(weight.device) != (9, 0)
        or "H200" not in torch.cuda.get_device_name(weight.device)
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    if layer._post_expert_norm is not norm:
        layer.set_post_expert_norm(norm)
    entry = getattr(layer, "_official_moe_entry", None)
    if entry is not None and entry[0] == _key(layer):
        return entry[1] is not None
    state = _prepare(layer)
    layer._official_moe_entry = (_key(layer), state)
    return state is not None


def try_run(layer, x, scores, ids, post_expert_norm):
    if not _input_eligible(layer, x, scores, ids):
        return None
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    if (
        not isinstance(post_expert_norm, MuseSpark1xRMSNormWithInputScale)
        or post_expert_norm.eps != 1e-8
    ):
        return None
    if layer._post_expert_norm is not post_expert_norm:
        if torch.cuda.is_current_stream_capturing():
            return None
        layer.set_post_expert_norm(post_expert_norm)
    if not _eligible(layer, x, scores, ids):
        return None
    entry = getattr(layer, "_official_moe_entry", None)
    if entry is None or entry[0] != _key(layer):
        if torch.cuda.is_current_stream_capturing():
            return None
        state = _prepare(layer)
        # Preparation can replace weight storage, so bind its final signature.
        layer._official_moe_entry = (_key(layer), state)
    else:
        state = entry[1]
    if state is None:
        return None
    _storage(layer)
    # Medium turns stream each expert's weights in a single whole-K call.
    if 385 <= x.shape[0] <= 1024:
        return _run_medium(state, x, scores, ids)
    # Grouped execution batches small token-tile stages for prefill.
    # Decode and smaller verify blocks retain the selected WGS path.
    if x.shape[0] >= 512:
        prefill = state.get("prefill")
        if prefill is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            prefill = _prefill.prepare(layer, post_expert_norm)
            state["prefill"] = prefill
        return _prefill.run(prefill, x, scores, ids)
    index = ids.to(torch.int32).contiguous()
    if index.data_ptr() & 15:
        index = index.clone()
    weights = scores.to(torch.float32).contiguous()
    outputs = []
    for start in range(0, x.shape[0], 384):
        part = x[start : start + 384]
        out = torch.empty_like(part)
        skinny = part.shape[0] <= 8
        scratch = _new_scratch(x.device, part.shape[0], state["grid"], skinny=skinny)
        ext = state["tiny_ext"] if skinny else state["ext"]
        weight_bank = state["tiny_w"] if skinny else state["w"]
        ext.okc_run(
            weight_bank,
            scratch,
            part,
            index[start : start + 384],
            weights[start : start + 384],
            out,
            state["lo"],
            32,
            state["grid"],
        )
        outputs.append(out)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
