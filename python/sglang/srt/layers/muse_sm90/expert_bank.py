"""One resident NVFP4 expert bank and its two readers: prefill first, then decode."""
from sglang.kernels.jit.utils.nvrtc import nvrtc_supported
from sglang.srt.layers.muse_sm90.common import stock_path

_warmed = False


def build_banks(layer):
    """Build the resident bank and compile the prefill reader's kernels once, before graph capture."""
    global _warmed
    if stock_path("experts") or not nvrtc_supported():
        return {}
    from sglang.srt.layers.muse_sm90 import experts_decode, prefill_reader

    bank = experts_decode.bank_build(layer)
    if bank is None:
        return {}
    if not _warmed:
        prefill_reader.warm(bank)
        _warmed = True
    return {"decode": bank}


def bank_forward(experts, hidden_states, *args):
    """Run the first reader that takes this shape (None declines it); fail if neither does."""
    if not getattr(experts, "muse_banks", None):
        return None
    from sglang.srt.layers.muse_sm90 import experts_decode, prefill_reader

    for forward in (prefill_reader.prefill_reader, experts_decode.bank_forward):
        out = forward(experts, hidden_states, *args)
        if out is not None:
            return out
    raise RuntimeError(f"no expert reader for {hidden_states.shape[0]} tokens; "
                       "native weights were released and no Marlin layout remains")
