"""Limit split-KV to one CTA wave for eligible SM90 FA3 verify calls.

Split partials and their reduction remain in FP32.
"""

# SM90 FA3 tiles have kBlockM >= 64, so these packed rows fit in one M block.
_MAX_PACKED_Q_ROWS = 64

_MIN_CAP = 2
_MAX_CAP = 3


def fa3_one_wave_num_splits(
    *,
    default: int,
    batch_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    max_seqlen_q: int,
    num_sms: int | None,
) -> int:
    """Cap automatic split selection using host-side dimensions."""
    if num_sms is None or default != 0 or batch_size <= 0 or num_kv_heads <= 0:
        return default
    packed_q_rows = max_seqlen_q * (num_q_heads // num_kv_heads)
    if packed_q_rows > _MAX_PACKED_Q_ROWS:
        return default
    cap = num_sms // (batch_size * num_kv_heads)
    return cap if _MIN_CAP <= cap <= _MAX_CAP else default
