# Copyright 2026. Apache-2.0; see SGLang LICENSE.
"""Admit the released DFlash finish/RMSNorm fusion with stock norm semantics."""
import torch


def finish_norm(x, delta, base, residual, weight, eps, block_size=8):
    from sglang.srt.layers.muse_official_dflash_cute_norm import finish_norm as run

    return run(x, delta, base, residual, weight, eps, block_size=block_size)


def try_finish_norm(conv, x, delta, residual, norm):
    from sglang.kernels.fused_op import get_fused_op_backend
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.models.dflash import DFlashGroupedConv

    # This path implements the released two-tap BF16 convolution and standard
    # CUDA residual RMSNorm. Specialized norm semantics use their stock path.
    if (
        type(conv) is not DFlashGroupedConv
        or type(norm) is not RMSNorm
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not x.is_cuda
        or torch.version.hip is not None
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != 8192
        or x.shape[0] == 0
        or not x.is_contiguous()
        or residual is None
        or residual.shape != x.shape
        or residual.dtype != x.dtype
        or residual.device != x.device
        or not residual.is_contiguous()
        or x.data_ptr() % 128 != 0
        or residual.data_ptr() % 128 != 0
        or delta.data_ptr() % 16 != 0
        or conv.base_kernel.data_ptr() % 16 != 0
        or norm.weight.data_ptr() % 16 != 0
        or x.untyped_storage().data_ptr() == residual.untyped_storage().data_ptr()
        or delta.shape != (x.shape[0], 2, 512)
        or delta.dtype != x.dtype
        or delta.device != x.device
        or conv.block_size <= 0
        or conv.taps != 2
        or conv.group_size != 16
        or conv.num_groups != 512
        or tuple(conv.base_kernel.shape) != (2, 2, 8192)
        or not conv.base_kernel.is_contiguous()
        or conv.base_kernel.dtype != x.dtype
        or conv.base_kernel.device != x.device
        or tuple(norm.weight.shape) != (8192,)
        or not norm.weight.is_contiguous()
        or norm.weight.dtype != x.dtype
        or norm.weight.device != x.device
        or norm.variance_size_override is not None
        or norm.cast_x_before_out_mul
        or norm.fp32_residual
        or norm.override_orig_dtype is not None
        or not norm.has_weight
        or norm._quant_linear is not None
        or get_fused_op_backend() is not None
        or is_batch_invariant_mode_enabled()
    ):
        return None
    method = norm._forward_method or norm._resolve_forward_method()
    if getattr(method, "__func__", None) is not RMSNorm.forward_cuda:
        return None
    if torch.cuda.get_device_capability(x.device)[0] != 9:
        return None
    return finish_norm(x, delta, conv.base_kernel[1], residual, norm.weight, norm.variance_epsilon, conv.block_size)
