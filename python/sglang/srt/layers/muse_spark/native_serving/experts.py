"""Selected persistent decode and grouped prefill at SGLang's expert boundary.

The selected decode readers form exact BF16 fragments from the same grouped
code and scale order used by prefill. Original checkpoint storage is released
as each layer finishes preparation.
"""
import torch
from .build import grouped, glue, persistent
from .packing import _repack

_TINY = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_EPI4=0', '-DOKC_FAST1=2',
         '-DOKC_L2H=0', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1',
         '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1')
_TINY2 = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0',
          '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1',
          '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1')
_MID = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0',
        '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0',
        '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2',
        '-DOKC_FINPF=1')
_MAIN = ('-DOKC_NW=16', '-DOKC_FAST1=0', '-DOKC_EPI4=0', '-DOKC_WGS=1')
_SFX = ('-DOKC_PRMTSC=1',)
_CHUNK = 384
_EMAX = _CHUNK * 8
_WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
_WGS_XROWS = _EMAX + 8 * (32 + _EMAX // 32 + 8)
_SCRATCH = {}


def _shared_scratch(device):
    """One scratch arena per rank; model layers execute serially after router join."""
    key = device.index
    if key not in _SCRATCH:
        _SCRATCH[key] = [
            torch.zeros(8 + 1024 + _EMAX, dtype=torch.int32, device=device),
            torch.zeros(_EMAX + _EMAX * 4096 + _WGS_FIXF, dtype=torch.float32, device=device),
            torch.zeros((_EMAX + 2 * _WGS_XROWS) * 4096, dtype=torch.bfloat16, device=device),
        ]
    return _SCRATCH[key]


def eligible(layer):
    norm = getattr(layer, 'post_expert_norm', None)
    if (norm is None or type(norm).__name__ != 'MuseSpark1xRMSNormWithInputScale'
            or norm.eps != 1e-8 or norm.weight is None
            or norm.weight.dtype != torch.bfloat16 or norm.weight.shape != (4096,)
            or getattr(layer, '_native_pre_norm_eps', None) != 1e-5
            or layer.params_dtype != torch.bfloat16 or layer.top_k != 8
            or layer.global_num_experts != 256):
        return False
    valid = (torch.cuda.is_available() and layer.gate_up_proj.is_cuda
            and torch.cuda.get_device_capability(layer.gate_up_proj.device) == (9, 0)
            and layer.gate_up_proj.shape == (32, 8192, 2048)
            and layer.down_proj.shape == (32, 4096, 2048)
            and layer.gate_up_proj.dtype == torch.uint8
            and layer.down_proj.dtype == torch.uint8
            and layer.gate_up_proj_weight_scale.dtype == torch.float8_e4m3fn
            and layer.down_proj_weight_scale.dtype == torch.float8_e4m3fn
            and layer.gate_up_proj_weight_scale.shape == (32, 8192, 256)
            and layer.down_proj_weight_scale.shape == (32, 4096, 256)
            and layer.gate_up_proj_weight_scale_2.dtype == torch.float32
            and layer.down_proj_weight_scale_2.dtype == torch.float32)
    if not valid:
        return False
    # The selected WGS scale decode is exact for positive-normal E4M3 only.
    return all(bool(((scale.view(torch.uint8) >= 8) &
                     (scale.view(torch.uint8) <= 126)).all()) for scale in
               (layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale))


@torch.no_grad()
def prepare(layer):
    """Called instead of Marlin repacking, before canonical weights are deleted."""
    layer._native_fast_scale = True  # eligible() checked every scale byte
    grouped(True)
    glue()
    packed_weights = []
    for index, (wname, sname, gated) in enumerate((
        ('gate_up_proj', 'gate_up_proj_weight_scale', True),
        ('down_proj', 'down_proj_weight_scale', False),
    )):
        weight, scale = getattr(layer, wname), getattr(layer, sname)
        packed = _repack(weight, scale, gated)
        buffers = getattr(layer, '_native_raw_buffers', ())
        shared = buffers[index] if len(buffers) == 2 else None
        if (shared is not None and shared.device == weight.device
                and shared.numel() == packed.numel()
                and weight.untyped_storage().data_ptr() == shared.data_ptr()
                and scale.untyped_storage().data_ptr() == shared.data_ptr()):
            # Loaders normally copy into these views. A staging loader may
            # replace Parameter.data, in which case keep the original pack.
            shared.copy_(packed.view(-1))
            packed = shared.view_as(packed)
        flat = packed.view(-1)
        # Both parameter views retain the grouped allocation until the layer
        # is destroyed. Selected decode and prefill read the same packed base.
        weight.data = flat[:weight.numel()].view(weight.shape)
        scale.data = flat[4096:4096 + scale.numel()].view(scale.dtype).view(scale.shape)
        packed_weights.append(packed)
    layer._native_grouped = tuple(packed_weights)
    if hasattr(layer, '_native_raw_buffers'):
        del layer._native_raw_buffers
    layer._native_unit_codes = layer._native_grouped  # legacy pointer slots alias the one stored code order
    # Match the pinned Marlin path's gate-column global scale convention.
    gs = layer.gate_up_proj_weight_scale_2
    layer._native_gate_scale = (gs[:, 0] if gs.ndim == 2 else gs).contiguous()
    layer._native_modules = tuple(persistent(d + _SFX) for d in (_TINY, _TINY2, _MID, _MAIN))
    a, b = layer._native_unit_codes
    ga, gb = layer._native_grouped
    layer._native_maps_tiny = layer._native_modules[0].okc_prepare_maps(a, ga, b, gb)
    layer._native_maps_wgs = layer._native_modules[3].okc_prepare_maps(a, ga, b, gb)
    layer._native_scratch = _shared_scratch(a.device)
    layer._native_grid = torch.cuda.get_device_properties(a.device).multi_processor_count
    layer._native_experts_ready = True


def run(layer, hidden, scores, ids, post_norm, pre_norm=None, pre_normalized=False):
    if hidden.shape[0] == 0:
        return torch.empty_like(hidden)
    if post_norm is None or post_norm.eps != 1e-8:
        raise ValueError('Native Muse experts require the supported post-expert RMS norm')
    if pre_norm is not None and pre_norm.eps != 1e-5:
        raise ValueError('Unsupported pre-expert RMS epsilon')
    if hidden.shape[0] <= 256 and pre_norm is not None:
        return _run_decode(layer, hidden, scores, ids, post_norm, pre_norm, pre_normalized)
    return _run_prefill(layer, hidden, scores, ids, post_norm, pre_norm)


def _run_decode(layer, hidden, scores, ids, post_norm, pre_norm, pre_normalized=False):
    variant = (0 if hidden.shape[0] <= 4 else 1 if hidden.shape[0] <= 8 else
               2 if hidden.shape[0] <= 16 else 3)
    mod, utility = layer._native_modules[variant], glue()
    maps = layer._native_maps_wgs if hidden.shape[0] > 16 else layer._native_maps_tiny
    x = hidden if pre_normalized else utility.decode_norm(hidden, pre_norm._get_effective_weight())
    ids = ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    scores = scores.to(torch.float32).contiguous()
    a, b = layer._native_unit_codes
    ga, gb = layer._native_grouped
    gate, down = layer._native_gate_scale, layer.down_proj_weight_scale_2
    post_gain = post_norm._get_effective_weight()
    lut = a  # PRMT scale path consumes no LUT; field remains a valid pointer.
    weights = [a, a, gate, b, b, down, lut, post_gain,
               a, b, a, b, a, b, ga, gb]
    out = torch.empty_like(x)
    mod.okc_run(weights, layer._native_scratch, maps, x, ids, scores, out,
                layer.local_expert_offset, 32, layer._native_grid)
    return out


def _run_prefill(layer, hidden, scores, ids, post_norm, pre_norm):
    mod, utility = grouped(layer._native_fast_scale), glue()
    t, device = hidden.shape[0], hidden.device
    scores = scores.float().contiguous()
    local, pos, count = utility.positions_local(ids.contiguous(), layer.local_expert_offset)
    maxrows, maxtiles = t*8+32*256, t*8//32+64
    opts = dict(device=device, dtype=torch.int32)
    offsets, rows = torch.empty(32, **opts), torch.empty(32, **opts)
    tiles, ntiles = torch.empty((maxtiles, 4), **opts), torch.empty(1, **opts)
    xt = torch.empty((maxrows,4096), device=device, dtype=torch.bfloat16)
    rrow = torch.empty_like(local)
    empty = torch.empty(0, device=device, dtype=torch.bfloat16)
    pre_gain = empty if pre_norm is None else pre_norm._get_effective_weight()
    post_gain = post_norm._get_effective_weight()
    fine = int(t >= 2048)
    mod.moe_gather_plan(hidden, pre_gain, local, pos, count, xt, rrow, offsets,
                        tiles, ntiles, rows, 1 | (fine << 8))
    inter, y = torch.empty_like(xt), torch.empty_like(xt)
    counters = torch.zeros(1+maxtiles, **opts)
    mod.moe_fused(layer.gate_up_proj, layer.down_proj,
        layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale,
        xt, inter, y, tiles, ntiles, layer._native_gate_scale,
        layer.down_proj_weight_scale_2, torch.cuda.get_device_properties(device).multi_processor_count,
        227*1024, counters[:1], counters[1:], fine)
    out = torch.empty_like(hidden)
    mod.moe_combine(y, rrow, local, scores, post_gain, out)
    return out
