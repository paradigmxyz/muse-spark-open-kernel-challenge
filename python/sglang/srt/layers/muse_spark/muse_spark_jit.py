# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): new file, the one loader of the CUDA sources beside it.
"""Build and load a CUDA source of this folder for SM90; ranks that start together wait on torch's build lock."""
import os
def load_cuda(name, source, cpp, functions, std="c++20", flags=()):
    from torch.utils.cpp_extension import load_inline
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), source)) as f:
        cuda = f.read()
    return load_inline(name, cpp_sources=cpp, cuda_sources=cuda, functions=functions, no_implicit_headers=True,
                       with_pytorch_error_handling=False, verbose=False,
                       extra_cuda_cflags=["-O3", "-std=" + std, "-gencode=arch=compute_90a,code=sm_90a", *flags])
