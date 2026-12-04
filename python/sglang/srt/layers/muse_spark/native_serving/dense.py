"""One-token BF16 projection on canonical row-major weights."""
import torch
from pathlib import Path
from .build import load_inline, source
_MODULE = None


def try_linear(x, weight, bias=None, addend=None):
    if (bias is None and addend is None and x.ndim == 2 and weight.ndim == 2
            and tuple(weight.shape) == (2304, 8192) and x.shape[0] in (1, 8, 16)):
        from .projection import try_qkv
        selected = try_qkv(x, weight)
        if selected is not None:
            return selected
    if (bias is None and addend is None and x.ndim == 2 and weight.ndim == 2
            and tuple(weight.shape) == (4096, 8192) and 1 <= x.shape[0] <= 16):
        from .projection import try_pooler
        selected = try_pooler(x, weight)
        if selected is not None:
            return selected
    if (bias is not None or addend is not None or x.ndim != 2 or weight.ndim != 2
            or x.shape[0] != 1 or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or not x.is_cuda or weight.device != x.device
            or not x.is_contiguous() or not weight.is_contiguous()
            or x.data_ptr() % 16 or weight.data_ptr() % 16
            or weight.shape[1] != x.shape[1]
            or tuple(weight.shape) not in ((2304,8192),(8192,1024),(4096,8192),(8192,4096))
            or torch.cuda.get_device_capability(x.device) != (9,0)):
        return None
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline('muse_serving_dense',cpp_sources='',
            cuda_sources=source(Path(__file__).with_suffix('.cu')),
            extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'])
    out = torch.empty((1,weight.shape[0]),device=x.device,dtype=x.dtype)
    _MODULE.dense(x,weight,out)
    return out
