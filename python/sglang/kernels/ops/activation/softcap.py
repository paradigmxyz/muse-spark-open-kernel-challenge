import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def softcap_inplace_logits_kernel(
    full_logits_ptr,
    softcapping_value,
    ncols,
    row_stride,
    BLOCK_SIZE: tl.constexpr,
    output_ptr=None,
    output_row_stride=0,
    CAST_TO_FP32: tl.constexpr = False,
    APPLY_SOFTCAP: tl.constexpr = True,
):
    row = tl.program_id(1).to(tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < ncols

    # Load values
    row_ptr = full_logits_ptr + row * row_stride
    x = tl.load(row_ptr + offsets, mask=mask)
    if CAST_TO_FP32:
        x = x.to(tl.float32)

    if APPLY_SOFTCAP:
        x = x / softcapping_value
        x = libdevice.tanh(x)
        x = x * softcapping_value

    # Store result
    if CAST_TO_FP32:
        tl.store(output_ptr + row * output_row_stride + offsets, x, mask=mask)
    else:
        tl.store(row_ptr + offsets, x, mask=mask)


def _softcap_logits(full_logits, final_logit_softcapping, output=None):
    if output is not None:
        assert output.shape == full_logits.shape and output.dtype == torch.float32
    if full_logits.is_contiguous() and (output is None or output.is_contiguous()):
        nrows, ncols = 1, full_logits.numel()
        row_stride = ncols
    else:
        assert full_logits.ndim == 2, "non-contiguous softcap requires 2D tensor"
        assert full_logits.stride(1) == 1, (
            "non-contiguous softcap requires contiguous columns"
        )
        nrows, ncols = full_logits.shape
        row_stride = full_logits.stride(0)
        if output is not None:
            assert output.stride(1) == 1 and (
                nrows <= 1 or output.stride(0) >= ncols
            ), "softcap output requires contiguous, non-overlapping rows"

    BLOCK_SIZE = 1024
    grid = ((ncols + BLOCK_SIZE - 1) // BLOCK_SIZE, nrows)

    softcap_inplace_logits_kernel[grid](
        full_logits_ptr=full_logits,
        softcapping_value=final_logit_softcapping,
        ncols=ncols,
        row_stride=row_stride,
        BLOCK_SIZE=BLOCK_SIZE,
        output_ptr=output,
        output_row_stride=(ncols if nrows == 1 else output.stride(0))
        if output is not None
        else 0,
        CAST_TO_FP32=output is not None,
        APPLY_SOFTCAP=final_logit_softcapping is not None,
    )
    return full_logits if output is None else output


def softcap_inplace_logits(full_logits, final_logit_softcapping):
    return _softcap_logits(full_logits, final_logit_softcapping)


def softcap_to_float32_logits(logits, final_logit_softcapping, output):
    """Write softcapped FP32 logits to an equally shaped, row-contiguous output."""
    return _softcap_logits(logits, final_logit_softcapping, output)


def cast_to_float32_logits(logits, output):
    """Write FP32 logits to an equally shaped, row-contiguous output."""
    return _softcap_logits(logits, None, output)


@triton.jit
def _gathered_softcap_logits_kernel(
    gathered_ptr,
    output_ptr,
    num_tokens,
    shard_width,
    vocab_size,
    output_row_stride,
    softcapping_value,
    BLOCK_SIZE: tl.constexpr,
    APPLY_SOFTCAP: tl.constexpr = True,
):
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < vocab_size
    shard = cols // shard_width
    x = tl.load(
        gathered_ptr
        + (shard * num_tokens + row) * shard_width
        + cols
        - shard * shard_width,
        mask=mask,
    )
    if APPLY_SOFTCAP:
        x = x / softcapping_value
        x = libdevice.tanh(x)
        x = x * softcapping_value
    tl.store(output_ptr + row * output_row_stride + cols, x, mask=mask)


def gathered_softcap_logits(gathered, final_logit_softcapping, output):
    """Softcap rank-major all-gathered logits ``[world, tokens, shard]`` into
    vocab-major ``output[tokens, :vocab]`` in one pass."""
    world, num_tokens, shard_width = gathered.shape
    vocab_size = output.shape[1]
    assert gathered.is_contiguous() and output.stride(1) == 1
    assert output.shape[0] == num_tokens and vocab_size <= world * shard_width
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(vocab_size, BLOCK_SIZE), num_tokens)
    _gathered_softcap_logits_kernel[grid](
        gathered,
        output,
        num_tokens,
        shard_width,
        vocab_size,
        output.stride(0),
        float(final_logit_softcapping) if final_logit_softcapping is not None else 1.0,
        BLOCK_SIZE=BLOCK_SIZE,
        APPLY_SOFTCAP=final_logit_softcapping is not None,
    )
    return output


def gathered_copy_logits(gathered, output):
    """Transpose rank-major all-gathered logits ``[world, tokens, shard]`` into
    vocab-major ``output[tokens, :vocab]`` when softcap was applied per shard."""
    return gathered_softcap_logits(gathered, None, output)


@triton.jit
def _softcap_temp_scale_shard_kernel(
    logits_ptr,
    temp_ptr,
    out_ptr,
    logits_row_stride,
    out_row_stride,
    temp_stride,
    rows_per_request,
    valid_width,
    out_width,
    softcapping_value,
    APPLY_SOFTCAP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_mask = cols < out_width
    valid_mask = cols < valid_width
    temp = tl.load(temp_ptr + (row // rows_per_request) * temp_stride).to(tl.float32)
    x = tl.load(
        logits_ptr + row * logits_row_stride + cols, mask=valid_mask, other=0.0
    ).to(tl.float32)
    if APPLY_SOFTCAP:
        x = x / softcapping_value
        x = libdevice.tanh(x)
        x = x * softcapping_value
    x = tl.where(valid_mask, x / temp, -float("inf"))
    tl.store(out_ptr + row * out_row_stride + cols, x, mask=out_mask)


def softcap_temp_scale_shard(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rows_per_request: int,
    valid_width: int,
    final_logit_softcapping,
    min_width: int = 1,
) -> torch.Tensor:
    """Apply optional softcap, temperature scaling, and ``col >= valid_width`` masking
    to a ``[num_tokens, shard_width]`` vocab shard (in-place when ``shard_width >= min_width``)."""
    num_tokens, shard_width = logits.shape
    out_width = max(shard_width, int(min_width))
    valid_width = max(0, min(int(valid_width), shard_width))
    if not logits.is_cuda:
        bs = num_tokens // rows_per_request
        temps = torch.repeat_interleave(
            temperatures.reshape(bs).to(torch.float32), rows_per_request, dim=0
        )[:, None]
        out = torch.full(
            (num_tokens, out_width),
            float("-inf"),
            dtype=torch.float32,
            device=logits.device,
        )
        if valid_width > 0:
            sub = logits[:, :valid_width].to(torch.float32)
            if final_logit_softcapping is not None:
                s = float(final_logit_softcapping)
                sub = torch.tanh(sub / s) * s
            out[:, :valid_width] = sub / temps
        return out

    if out_width == shard_width and logits.dtype == torch.float32 and logits.stride(1) == 1:
        out = logits
    else:
        out = torch.empty((num_tokens, out_width), dtype=torch.float32, device=logits.device)
    if num_tokens == 0 or out_width == 0:
        return out
    temps_1d = temperatures.reshape(num_tokens // rows_per_request)
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(out_width, BLOCK_SIZE), num_tokens)
    _softcap_temp_scale_shard_kernel[grid](
        logits,
        temps_1d,
        out,
        logits.stride(0),
        out.stride(0),
        temps_1d.stride(0),
        int(rows_per_request),
        valid_width,
        out_width,
        float(final_logit_softcapping) if final_logit_softcapping is not None else 1.0,
        APPLY_SOFTCAP=final_logit_softcapping is not None,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out
