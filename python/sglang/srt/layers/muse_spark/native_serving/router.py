"""Selected FP32 M1/M8 router at MuseSpark1xRouter.forward's stock boundary."""
from pathlib import Path
import torch
from .build import load_inline, source
_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline('muse_serving_router_fp32',
            cpp_sources='void run(at::Tensor,at::Tensor,at::Tensor);',
            cuda_sources=source(Path(__file__).with_name('router_fp32.cu')),
            functions=['run'],
            extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a'])
    return _MODULE


def prepare(weight):
    if (tuple(weight.shape) == (256,8192) and weight.dtype == torch.float32
            and weight.is_cuda and weight.is_contiguous()
            and torch.cuda.get_device_capability(weight.device) == (9,0)):
        _module()


def try_forward(x, weight):
    if (x.ndim != 2 or tuple(x.shape) not in ((1,8192),(8,8192))
            or tuple(weight.shape) != (256,8192)
            or x.dtype != torch.float32 or weight.dtype != torch.float32
            or not x.is_cuda or x.device != weight.device
            or not x.is_contiguous() or not weight.is_contiguous()
            or x.data_ptr() % 16 or weight.data_ptr() % 16
            or torch.cuda.get_device_capability(x.device) != (9,0)):
        return None
    out=torch.empty((x.shape[0],256),device=x.device,dtype=torch.float32)
    _module().run(x,weight,out)
    return out
