"""Fuse the released DFlash2 FP32 unary transform without algebraic changes."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _mul_rn(x, value: tl.constexpr):
    scalar = tl.full((), value, tl.float32)
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f",
        args=[x, scalar], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _transform(X, SIZE: tl.constexpr, STAGE: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offset, offset < SIZE, 0)
    x = _mul_rn(x, 0.1767766952966369)
    if STAGE >= 2:
        # ATen CUDA scalar division multiplies by its rounded FP32 reciprocal.
        x = _mul_rn(x, 1.0 / 20.0)
    if STAGE >= 3:
        # Rounded tanh equals x for every FP32 subnormal. Keep the source bits.
        source_bits = x.to(tl.uint32, bitcast=True)
        tanh_bits = libdevice.tanh(x).to(tl.uint32, bitcast=True)
        tiny = (source_bits & 0x7fffffff) < 0x00800000
        x = tl.where(tiny, source_bits, tanh_bits).to(tl.float32, bitcast=True)
    if STAGE >= 4:
        x = _mul_rn(x, 20.0)
    tl.store(X + offset, x, offset < SIZE)


def transform_unary_inplace(logits, stage=4):
    """Use only the released FP32, contiguous input and scalar configuration."""
    if logits.dtype != torch.float32 or not logits.is_cuda or not logits.is_contiguous():
        raise ValueError("The research helper requires contiguous CUDA FP32 logits.")
    if stage not in (1, 2, 3, 4):
        raise ValueError("The diagnostic stage must be one through four.")
    _transform[(triton.cdiv(logits.numel(), 256),)](
        logits, logits.numel(), stage, 256, num_warps=4,
    )
    return logits
