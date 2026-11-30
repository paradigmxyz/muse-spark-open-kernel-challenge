# Copyright 2026. Apache-2.0; CUDA's PyTorch attribution/license is in its source.
"""Fuse the final residual's BF16 cast with the stock-order weighted RMSNorm."""
from pathlib import Path
import hashlib
import torch
from torch.nn.modules import module as nn_module
from torch.utils.cpp_extension import load_inline
from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

_SOURCE=Path(__file__).with_name('muse_official_final_norm.cu').read_text()
_CPP='#include <torch/extension.h>\ntorch::Tensor okc_final_norm(torch::Tensor x, torch::Tensor weight, double eps);'
_EXT=None
_READY=set()
_FORWARD=MuseSpark1xRMSNorm.forward
_WEIGHT=MuseSpark1xRMSNorm._get_effective_weight

def _extension():
    global _EXT
    if _EXT is None:
        _EXT=load_inline('muse_final_norm_'+hashlib.sha256(_SOURCE.encode()).hexdigest()[:16],
            cpp_sources=_CPP,cuda_sources=_SOURCE,functions=['okc_final_norm'],
            extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','-lineinfo'])
    return _EXT

def _weight(norm, dtype):
    if type(norm) is not MuseSpark1xRMSNorm or dtype != torch.bfloat16:
        return None
    if getattr(norm.forward,'__func__',None) is not _FORWARD or getattr(norm._get_effective_weight,'__func__',None) is not _WEIGHT:
        return None
    if norm.hidden_size != 8192:
        return None
    w=norm._frozen_weight if norm.zero_centered_gamma else norm.weight
    if w is None or not w.is_cuda or w.dtype != dtype or w.shape != (8192,) or not w.is_contiguous():
        return None
    return w

@torch.no_grad()
def prepare(norm, dtype):
    w=_weight(norm,dtype)
    if w is None or torch.version.git_version != '5c4886908584029761b579af026dcfb627c84070':
        return False
    if torch.cuda.get_device_capability(w.device)!=(9,0) or 'H200' not in torch.cuda.get_device_name(w.device):
        return False
    try:
        with torch.cuda.device(w.device):
            # Disposable constants load the CUDA module before graph capture.
            _extension().okc_final_norm(torch.zeros((1,8192),device=w.device,dtype=torch.float32),w,norm.eps)
        _READY.add(w.device.index)
        return True
    except (OSError,RuntimeError):
        return False

def try_run(x, norm, dtype):
    if torch.compiler.is_compiling() or torch.is_grad_enabled() or torch.is_autocast_enabled():
        return None
    if _EXT is None or x.device.index not in _READY:
        return None
    if norm._forward_hooks or norm._forward_pre_hooks or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks:
        return None
    if x.dtype != torch.float32 or x.ndim != 2 or x.shape[1] != 8192 or not 1 <= x.shape[0] <= 512 or not x.is_contiguous():
        return None
    w=_weight(norm,dtype)
    if w is None or w.device != x.device:
        return None
    return _EXT.okc_final_norm(x,w,norm.eps)
