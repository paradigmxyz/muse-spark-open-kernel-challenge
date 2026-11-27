"""Selected split-router WGS path for measured M16/M32 serving shapes.

Prepare after model weights load. Other shapes retain stock forward_split2.
"""
from pathlib import Path

import torch

from sglang.srt.layers.muse_spark.native_serving.build import load_inline, source


PLANS = {
    16: (0, 16),   # selected BN64, XR16, QS6, LAG1, S16
    32: (1, 24),   # selected BN64, XR32, QS4, LAG1, S24
}
COUNTER_OFFSET = {16: 0, 24: 1024}
_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        cuda = Path(__file__).with_name('selected-rz-wgs-specialized.cu')
        _MODULE = load_inline(
            'muse_selected_rz_wgs_specialized',
            cpp_sources=('void rz_wg_run(at::Tensor, at::Tensor, at::Tensor, '
                         'at::Tensor, int, int);'),
            cuda_sources=source(cuda),
            functions=['rz_wg_run'],
            extra_cuda_cflags=['-O3', '-std=c++20',
                               '-gencode=arch=compute_90a,code=sm_90a'],
        )
    return _MODULE


def _key(weight):
    return (weight.data_ptr(), weight.storage_offset(), tuple(weight.shape),
            tuple(weight.stride()), weight._version, weight.device)


def _pack(hi, lo):
    # Exact selected _rz_wg_stream BN64 layout: [stage][N tile][hi,lo]
    # [64 rows][64 K]. Chunk c of 16 B in row r is stored at c ^ (r & 7).
    n, k = hi.shape
    rows = torch.arange(n, device=hi.device)
    swap = (torch.arange(8, device=hi.device)[None] ^ (rows[:, None] & 7))[
        :, None, :, None].expand(n, k // 64, 8, 8)

    def tiles(t):
        swizzled = t.view(torch.int16).reshape(n, k // 64, 8, 8)
        swizzled = swizzled.gather(2, swap).view(torch.bfloat16)
        return swizzled.reshape(n // 64, 64, k // 64, 64).permute(2, 0, 1, 3)

    return torch.stack([tiles(hi), tiles(lo)], dim=2).reshape(-1).contiguous()


def prepare(router):
    weight = router.weight
    previous = getattr(router, '_muse_selected_rz', None)
    if previous is not None and previous['key'] == _key(weight):
        return True
    router._muse_selected_rz = None  # release a reloaded weight's old pack
    if (tuple(weight.shape) != (256, 8192) or weight.dtype != torch.float32
            or not weight.is_cuda or not weight.is_contiguous()
            or torch.cuda.get_device_capability(weight.device) != (9, 0)):
        return False
    native = _module()
    hi = weight.to(torch.bfloat16)
    lo = (weight - hi.float()).to(torch.bfloat16)
    packed = _pack(hi, lo)
    assert packed.numel() * packed.element_size() == 8 * 1024 * 1024
    # Per-s counters prevent different split counts from sharing epochs.
    # Serial use across graph/stream paths still requires qualification.
    counters = torch.zeros(2 * 1024, device=weight.device, dtype=torch.int32)
    router._muse_selected_rz = {
        'key': _key(weight), 'packed': packed, 'counters': counters,
        'module': native,
    }
    return True


def try_forward_split2(router, hidden_states):
    m = hidden_states.shape[0] if hidden_states.ndim == 2 else -1
    state = getattr(router, '_muse_selected_rz', None)
    if (m not in PLANS or state is None
            or tuple(hidden_states.shape[1:]) != (8192,)
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_cuda or not hidden_states.is_contiguous()
            or router.weight.device != hidden_states.device
            or state['key'] != _key(router.weight)):
        return None
    which, split_count = PLANS[m]
    sms = torch.cuda.get_device_properties(hidden_states.device).multi_processor_count
    # The selected kernel's cross-CTA epoch barrier requires every CTA resident.
    if 4 * ((m + 63) // 64) * split_count > sms:
        return None
    offset = COUNTER_OFFSET[split_count]
    counters = state['counters'][offset:offset + 1024]
    out = torch.empty((m, 256), device=hidden_states.device, dtype=torch.float32)
    state['module'].rz_wg_run(hidden_states, state['packed'], out,
                              counters, which, split_count)
    return out
