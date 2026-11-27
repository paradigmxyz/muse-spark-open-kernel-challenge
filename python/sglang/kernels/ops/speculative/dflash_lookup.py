"""DFlashLookup.propose (srt/speculative/dflash_lookup.py) as one kernel launch."""

import functools
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "jit/csrc/speculative/dflash_lookup.cu"
_DECL = (
    "void lookup(int64_t threads, torch::Tensor hist, torch::Tensor tokens, torch::Tensor rows, torch::Tensor cur, "
    "int64_t n, bool rewrite, std::vector<torch::Tensor> out);"
)


@functools.cache
def build():
    from torch.utils.cpp_extension import load_inline

    ext = load_inline(
        name="dflash_lookup", cpp_sources=_DECL, cuda_sources=_SRC.read_text(), functions=["lookup"],
        extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3"],
    )
    # Threads per CTA. Arbitrary; not measured against 256 or 512.
    return functools.partial(ext.lookup, 1024)
