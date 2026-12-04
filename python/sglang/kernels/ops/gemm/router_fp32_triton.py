"""FP32 matrix-vector product for small CUDA router projections."""

import torch
import triton
import triton.language as tl


def _is_hopper(device):
    return torch.cuda.get_device_capability(device) == (9, 0)


@triton.jit
def _gemv(X, W, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(tl.cdiv(K, BLOCK)):
        k = start * BLOCK + i
        x = tl.load(X + k, k < K, other=0.0)
        w = tl.load(W + col * K + k, k < K, other=0.0)
        acc += x * w
    tl.store(Y + col, tl.sum(acc, axis=0))


def router_gemv_fp32(x: torch.Tensor, weight: torch.Tensor):
    """Return FP32 router logits on Hopper, or None when unsupported.

    The reduction uses FP32 inputs and accumulators. Its summation order may
    differ from cuBLAS, as for the existing CuTe router path.
    """
    if (
        not x.is_cuda
        or x.ndim != 2
        or x.shape[0] != 1
        or x.dtype != torch.float32
        or weight.ndim != 2
        or weight.dtype != torch.float32
        or weight.device != x.device
        or x.shape[1] != weight.shape[1]
        or x.shape[1] == 0
        or weight.shape[0] == 0
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.requires_grad
        or weight.requires_grad
        or torch.is_autocast_enabled()
        or torch.version.hip is not None
        or not _is_hopper(x.device)
    ):
        return None
    out = torch.empty((1, weight.shape[0]), device=x.device, dtype=torch.float32)
    _gemv[(weight.shape[0],)](x, weight, out, x.shape[1], BLOCK=1024, num_warps=4)
    return out
