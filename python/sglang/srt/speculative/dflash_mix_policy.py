"""When running DFLASH requests ride a prefill pass with their verify blocks."""

MIN_RIDER_ROWS = 32


def riders_admitted(num_running: int, tail_width: int, output_lens, few_riders: bool) -> bool:
    """From MIN_RIDER_ROWS rows always; below that only while some running request has decoded more
    than one verify block."""
    if num_running * tail_width >= MIN_RIDER_ROWS:
        return True
    return few_riders and num_running > 0 and any(n > tail_width for n in output_lens)
