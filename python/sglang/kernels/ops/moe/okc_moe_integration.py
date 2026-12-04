# SPDX-License-Identifier: Apache-2.0
# Single-layout serving integration; kernel attribution in okc_moe_license.py.
import time
import types

import torch

from sglang.kernels.ops.moe import okc_moe, okc_moe_status as status
from sglang.kernels.ops.moe.okc_moe_pack import unpack_expert

_FUSE_PRE_NORM = True  # Diagnostic variant changes only this switch.
_UNAVAILABLE = None


def try_prepare(layer, enabled, prefill=False):
    """Return False before any mutation if this layer needs stock Marlin."""
    global _UNAVAILABLE

    def retain_stock(reason):
        object.__setattr__(layer, '_okc_load_reason', 'native->stock:' + reason)
        return False

    if not enabled:
        return retain_stock('disabled-by-config')
    if _UNAVAILABLE is not None:
        return retain_stock(_UNAVAILABLE)
    if not layer.gate_up_proj.is_cuda:
        return retain_stock('requires-CUDA')
    if torch.cuda.get_device_capability(layer.gate_up_proj.device) != (9, 0):
        return retain_stock('requires-SM90')
    checks = (
        (layer.params_dtype == torch.bfloat16, 'requires-BF16'),
        (not getattr(layer, 'expert_tp', None), 'expert-TP-unsupported'),
        (layer.hidden_size == layer.intermediate_size_per_partition == 4096, 'requires-H4096-I4096'),
        (layer.num_local_experts == 32 and layer.global_num_experts == 256, 'requires-local32-global256'),
        (layer.top_k == 8, 'requires-top8'),
        (layer.quant_config.group_size == 16, 'requires-group16'),
    )
    failures = [reason for valid, reason in checks if not valid]
    if failures:
        return retain_stock(','.join(failures))
    if not (
        layer.gate_up_proj.shape == (32, 8192, 2048) and
        layer.down_proj.shape == (32, 4096, 2048) and
        layer.gate_up_proj_weight_scale.shape == (32, 8192, 256) and
        layer.down_proj_weight_scale.shape == (32, 4096, 256) and
        layer.gate_up_proj.dtype == layer.down_proj.dtype == torch.uint8 and
        layer.gate_up_proj_weight_scale.dtype ==
        layer.down_proj_weight_scale.dtype == torch.float8_e4m3fn and
        layer.gate_up_proj_weight_scale_2.shape in ((32,), (32, 2)) and
        layer.down_proj_weight_scale_2.shape == (32,) and
        layer.gate_up_proj_weight_scale_2.dtype ==
        layer.down_proj_weight_scale_2.dtype == torch.float32
    ):
        return retain_stock('weight-shape-or-dtype-contract')
    if not okc_moe._normal_scales(layer.gate_up_proj_weight_scale,
                                   layer.down_proj_weight_scale):
        return retain_stock('non-normal-FP8-scale')
    stage = 'native-compile'
    try:
        okc_moe._compile(prefill)
        stage = 'stock-fallback-JIT-prime'
        prime_started = time.perf_counter()
        # Prime stock's existing JIT entry points before any future graph fallback.
        from sglang.kernels.ops.quantization.gptq_marlin_repack import _jit_gptq_marlin_repack_module
        from sglang.kernels.ops.moe.moe_wna16_marlin import _jit_moe_wna16_marlin_module
        from sglang.kernels.ops.moe.moe_align import _jit_moe_align_module
        from sglang.kernels.ops.activation.activation import activation_module
        try:
            _jit_moe_align_module(torch.int32)
            activation_module(torch.bfloat16)
            _jit_gptq_marlin_repack_module()
            _jit_moe_wna16_marlin_module(torch.bfloat16, True, False)
        finally:
            status.STOCK_PRIME_SECONDS += time.perf_counter() - prime_started
        stage = 'native-shared-memory-init'
        okc_moe._MODULES[0].okc_init(layer.gate_up_proj.device.index)
        okc_moe._MODULES[1].grouped_init(layer.gate_up_proj.device.index)
    except Exception as exc:
        _UNAVAILABLE = stage + ':' + type(exc).__name__
        return retain_stock(_UNAVAILABLE)
    # All registered names, shapes and FP32 global-scale values remain intact.
    # Repacking cannot be retried after a partial failure: propagate such errors.
    with torch.no_grad():
        state = okc_moe.prepare_bank(
            layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data,
            layer.gate_up_proj_weight_scale_2.data,
            layer.down_proj.data, layer.down_proj_weight_scale.data,
            layer.down_proj_weight_scale_2.data, inplace=True)
    object.__setattr__(layer, '_okc_bank', state)
    object.__setattr__(layer, '_okc_load_modes', (
        'pre_norm=fused-when-supported' if _FUSE_PRE_NORM else 'pre_norm=stock-diagnostic',
        'PDL=off' if okc_moe._DISABLE_PDL else 'PDL=grouped-M2',
    ))
    return True


def fused_pre_norm_gain(layer, x, ids, scores, pre_norm, post_norm):
    """BF16 (1 + w) when the prefill consumer can normalize in its gather; else None: stock's norm runs first.

    Same arithmetic and single BF16 rounding as MuseSpark1xRMSNorm.forward (F.rms_norm). Only the exact module
    with its precomputed gain qualifies; anything else keeps the separate norm.
    """
    if not _FUSE_PRE_NORM:
        return None
    bank = layer._okc_bank
    if not bank.get('prefill') or x.shape[0] <= okc_moe._CHUNK:
        return None
    if layer._post_expert_norm is not post_norm:
        layer.set_post_expert_norm(post_norm)
    if not supported(layer, x, ids, scores):
        return None
    gain = getattr(pre_norm, '_frozen_weight', None)
    if (type(pre_norm).__name__ != 'MuseSpark1xRMSNorm' or gain is None or gain.dtype != torch.bfloat16 or
            gain.shape != (4096,) or gain.device != x.device or not gain.is_contiguous() or
            abs(pre_norm.eps - 1e-5) > 1e-12):
        return None
    return gain


def supported(layer, x, ids, scores):
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2 and
            x.shape[1] == 4096 and ids.shape == scores.shape == (x.shape[0], 8) and
            x.device == ids.device == scores.device == layer.gate_up_proj.device and
            layer._post_expert_norm_weight is not None and
            layer._post_expert_norm_weight_first and layer._post_expert_norm_eps == 1e-8)


def stock_outputs(layer, x, scores, ids):
    """Graph-safe, transient inverse repack for unsupported runtime contracts.

    No second layout survives the call. Normal batch sizes, including prefill,
    never take this deliberately conservative, expensive escape path.
    """
    from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.quantization.marlin_utils import marlin_permute_scales
    from sglang.srt.layers.quantization.marlin_utils_fp4 import nvfp4_marlin_process_global_scale

    dev = x.device
    perm = torch.empty(0, dtype=torch.int32, device=dev)
    banks = []
    for codes, scales, gate_up in (
        (layer.gate_up_proj, layer.gate_up_proj_weight_scale, True),
        (layer.down_proj, layer.down_proj_weight_scale, False),
    ):
        n = codes.shape[1]
        qw = torch.empty((32, 256, n * 2), dtype=torch.int32, device=dev)
        qs = torch.empty((32, 256, n), dtype=torch.float8_e4m3fn, device=dev)
        for expert in range(32):
            raw, sf = unpack_expert(codes[expert], scales[expert], gate_up)
            qw[expert].copy_(gptq_marlin_repack(raw.view(torch.int32).T.contiguous(), perm, 4096, n, 4))
            sf = marlin_permute_scales(sf.to(x.dtype).T.contiguous(), 4096, n, 16)
            # nvfp4_marlin_process_scales, without its host .all() diagnostic.
            # Scale domain was checked once, before committing the native bank.
            sf = sf.to(torch.float16).view(-1, 4)[:, [0, 2, 1, 3]].reshape(256, n)
            sf = ((sf * 128).view(torch.int16) << 1).view(torch.float8_e4m3fn)
            qs[expert].copy_(sf[:, 1::2])
        banks.extend((qw, qs))
    gs13 = layer.gate_up_proj_weight_scale_2
    if gs13.ndim == 2:
        gs13 = gs13[:, 0]
    proxy = types.SimpleNamespace(
        w13_weight=banks[0], w13_weight_scale=banks[1],
        w2_weight=banks[2], w2_weight_scale=banks[3],
        w13_weight_scale_2=nvfp4_marlin_process_global_scale(gs13.to(x.dtype)),
        w2_weight_scale_2=nvfp4_marlin_process_global_scale(layer.down_proj_weight_scale_2.to(x.dtype)),
        intermediate_size_per_partition=4096, num_local_experts=32,
        global_num_experts=256, _expert_map=layer._expert_map,
    )
    return MuseSpark1xFp4Experts._marlin_expert_outputs(proxy, x, scores, ids)
