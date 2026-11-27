"""DFlash decode block widths and KV reservation."""

NARROW_WIDTH = 8
WIDE_WIDTH = 16
WIDE_MAX_BS = 8


def select_dflash_width(batch_size: int, *, eligible: bool) -> int:
    return WIDE_WIDTH if eligible and 0 < batch_size <= WIDE_MAX_BS else NARROW_WIDTH


def block_view(buffer, batch_size: int, width: int):
    return buffer[: batch_size * width].view(batch_size, width)


def dflash_decode_reserve(current_width: int, last_width: int) -> int:
    """Reserve space for this block and up to one pending overlap commit."""
    return current_width + max(current_width, last_width)
