import torch
import triton
import triton.language as tl


@triton.jit
def _copy_field(src, dst, src_offset, dst_offset, mask):
    values = tl.load(src + src_offset, mask, other=0)
    tl.store(dst + dst_offset, values, mask)


@triton.jit
def _small_copy_kernel(
    sources,
    destinations,
    sizes,
    cols,
    source_strides,
    dest_strides,
    bit_widths,
    BLOCK: tl.constexpr,
):
    field = tl.program_id(0)
    offsets = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    for i in tl.static_range(len(bit_widths)):
        if field == i:
            row, col = offsets // (cols[i] >> 2), offsets % (cols[i] >> 2)
            src_offset = row * (source_strides[i][0] >> 2) + col * (source_strides[i][1] >> 2)
            dst_offset = row * (dest_strides[i][0] >> 2) + col * (dest_strides[i][1] >> 2)
            mask = offsets < (sizes[i] >> 2)
            src = (sources[i] >> 2) & ((1 << 60) - 1)
            dst = (destinations[i] >> 2) & ((1 << 60) - 1)
            bits = bit_widths[i] >> 2
            if bits == -32:
                _copy_field(
                    src.to(tl.pointer_type(tl.int32)),
                    dst.to(tl.pointer_type(tl.int64)),
                    src_offset, dst_offset, mask,
                )
            elif bits == -64:
                _copy_field(
                    src.to(tl.pointer_type(tl.int64)),
                    dst.to(tl.pointer_type(tl.int32)),
                    src_offset, dst_offset, mask,
                )
            elif bits == 8:
                _copy_field(
                    src.to(tl.pointer_type(tl.uint8)),
                    dst.to(tl.pointer_type(tl.uint8)),
                    src_offset, dst_offset, mask,
                )
            elif bits == 16:
                _copy_field(
                    src.to(tl.pointer_type(tl.uint16)),
                    dst.to(tl.pointer_type(tl.uint16)),
                    src_offset, dst_offset, mask,
                )
            elif bits == 32:
                _copy_field(
                    src.to(tl.pointer_type(tl.uint32)),
                    dst.to(tl.pointer_type(tl.uint32)),
                    src_offset, dst_offset, mask,
                )
            else:
                _copy_field(
                    src.to(tl.pointer_type(tl.uint64)),
                    dst.to(tl.pointer_type(tl.uint64)),
                    src_offset, dst_offset, mask,
                )


def try_small_copy(dsts, srcs):
    if len(dsts) < 2 or len(dsts) != len(srcs):
        return False
    supported = (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
    device = dsts[0].device
    if device.type != "cuda":
        return False
    sizes, cols, src_strides, dst_strides, bit_widths = [], [], [], [], []
    src_ranges, dst_ranges = [], []
    for dst, src in zip(dsts, srcs):
        if (
            dst.dtype not in supported
            or src.dtype not in supported
            or dst.device != device
            or src.device != device
            or dst.shape != src.shape
            or dst.ndim not in (1, 2)
            or dst.numel() > 8192
            or dst.requires_grad
            or src.requires_grad
            or src.is_neg()
            or dst.is_neg()
        ):
            return False
        same_dtype = dst.dtype == src.dtype
        if not same_dtype and not (
            dst.dtype in (torch.int32, torch.int64)
            and src.dtype in (torch.int32, torch.int64)
        ):
            return False
        n = dst.numel()
        c = max(dst.shape[-1], 1)
        ds = dst.stride() if dst.ndim == 2 else (0, dst.stride(0))
        ss = src.stride() if src.ndim == 2 else (0, src.stride(0))
        if ds[1] <= 0 or (dst.ndim == 2 and ds[0] < c * ds[1]):
            return False
        sizes.append(n)
        cols.append(c)
        src_strides.append(ss)
        dst_strides.append(ds)
        bit_widths.append(dst.element_size() * 8 if same_dtype else -8 * src.element_size())
        for tensor, ranges in ((src, src_ranges), (dst, dst_ranges)):
            first = tensor.data_ptr()
            extent = (
                (sum((d - 1) * s for d, s in zip(tensor.shape, tensor.stride())) + 1)
                * tensor.element_size()
                if n
                else 0
            )
            ranges.append((first, first + extent))
    for i, (first, last) in enumerate(dst_ranges):
        for j, (other_first, other_last) in enumerate(src_ranges):
            if first < other_last and other_first < last:
                if (
                    i != j
                    or dsts[i].data_ptr() != srcs[i].data_ptr()
                    or dsts[i].stride() != srcs[i].stride()
                    or dsts[i].dtype != srcs[i].dtype
                ):
                    return False
        for other_first, other_last in dst_ranges[:i]:
            if first < other_last and other_first < last:
                return False
    largest = max(sizes)
    if largest:
        addresses = [(4 * s.data_ptr() + 2 + (1 << 62), 4 * d.data_ptr() + 2 + (1 << 62)) for s, d in zip(srcs, dsts)]
        fields = [
            (a, b, 4 * n + 2, 4 * c + 2, (4 * ss[0] + 2, 4 * ss[1] + 2), (4 * ds[0] + 2, 4 * ds[1] + 2), 4 * w + 2)
            for (a, b), n, c, ss, ds, w in zip(addresses, sizes, cols, src_strides, dst_strides, bit_widths)
        ]
        fields += [fields[0]] * (-len(fields) % 8)
        _small_copy_kernel[(len(dsts), triton.cdiv(largest, 256))](*zip(*fields), BLOCK=256)
    return True


def prewarm_small_copy(device, max_fields=32):
    """Build the copy kernel for every padded field count up to max_fields at start-up."""
    for n in range(2, max_fields + 1, 8):
        buf = torch.zeros(2 * n, dtype=torch.int32, device=device)
        try_small_copy(list(buf[:n].split(1)), list(buf[n:].split(1)))
