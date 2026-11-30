"""Pinned-Torch DFlash global selection, preserving its selection and tie order.

Torch-derived comparison/network license:
From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

From Caffe2:

Copyright (c) 2016-present, Facebook Inc. All rights reserved.

All contributions by Facebook:
Copyright (c) 2016 Facebook Inc.

All contributions by Google:
Copyright (c) 2015 Google Inc.
All rights reserved.

All contributions by Yangqing Jia:
Copyright (c) 2015 Yangqing Jia
All rights reserved.

All contributions by Kakao Brain:
Copyright 2019-2020 Kakao Brain

All contributions by Cruise LLC:
Copyright (c) 2022 Cruise LLC.
All rights reserved.

All contributions by Tri Dao:
Copyright (c) 2024 Tri Dao.
All rights reserved.

All contributions by Arm:
Copyright (c) 2021, 2023-2025 Arm Limited and/or its affiliates

All contributions from Caffe:
Copyright(c) 2013, 2014, 2015, the respective contributors
All rights reserved.

All other contributions:
Copyright(c) 2015, 2016 the respective contributors
All rights reserved.

Caffe2 uses a copyright model similar to Caffe: each contributor holds
copyright over their contributions to Caffe2. The project versioning records
all such contribution and copyright details. If a contributor wants to further
mark their specific copyright on a particular contribution, they should
indicate their copyright solely in the commit message of the change when it is
committed.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

"""
from functools import lru_cache
import hashlib
from pathlib import Path

import torch
from sglang.srt.layers.muse_official_dflash_unary import is_hopper


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load_inline
    source = Path(__file__).with_suffix(".cu").read_text()
    return load_inline(
        name="muse_dflash_global_topk_" + hashlib.sha256(source.encode()).hexdigest()[:12],
        cpp_sources=("std::vector<torch::Tensor> fused_global_topk(torch::Tensor,torch::Tensor);"
                     "std::vector<torch::Tensor> fused_global_topk_packed(torch::Tensor);"),
        cuda_sources=source, functions=["fused_global_topk", "fused_global_topk_packed"],
        extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
        verbose=False,
    )


def try_run(scores, ids, k):
    if torch.is_grad_enabled() or torch.compiler.is_compiling() or k != 16:
        return None
    # Torch's tie order is implementation-specific: admit the tested image only.
    if (torch.__version__ != "2.14.1+cu130"
            or torch.version.git_version != "5c4886908584029761b579af026dcfb627c84070"):
        return None
    if not (scores.is_cuda and ids.is_cuda and scores.device == ids.device
            and scores.dtype == torch.float32 and ids.dtype == torch.int64
            and scores.ndim == 2 and scores.shape[0] > 0 and scores.shape[1] == 128
            and scores.shape == ids.shape and scores.is_contiguous()
            and ids.is_contiguous() and is_hopper(scores.device.index)):
        return None
    return _extension().fused_global_topk(scores, ids)


def try_packed(pairs, k):
    if torch.is_grad_enabled() or torch.compiler.is_compiling() or k != 16:
        return None
    if (torch.__version__ != "2.14.1+cu130"
            or torch.version.git_version != "5c4886908584029761b579af026dcfb627c84070"):
        return None
    if not (pairs.is_cuda and pairs.dtype == torch.int64 and pairs.ndim == 2
            and pairs.shape[0] > 0 and pairs.shape[1] == 128
            and pairs.is_contiguous() and is_hopper(pairs.device.index)):
        return None
    return _extension().fused_global_topk_packed(pairs)
