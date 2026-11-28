# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Patrick Steele <p@psteele.net>, <patrick@hyperprior.net>
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

"""Entry point of muse_verify_attn_sm90.cuh (speculative-verify attention on SM90 over an FP8 E4M3 KV cache) and the
per-device FP32 split workspace that every layer reuses. FlashAttentionBackend calls it only for the shapes the kernel
supports; every other call keeps FA3."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "muse_verify_attn_sm90",
        cuda_files=["muse_spark/muse_verify_attn_sm90.cuh"],
        cuda_wrappers=[("run", "sglang::muse_verify_attn::Run::run")],
        extra_dependencies=["cutlass"],
    )


class VerifyAttentionWorkspace:
    def __init__(self, device: torch.device):
        units = torch.cuda.get_device_properties(device).multi_processor_count
        self.partial_output = torch.empty(
            (units, 128, 64), dtype=torch.float32, device=device
        )
        self.partial_lse = torch.empty((units, 128), dtype=torch.float32, device=device)


def muse_verify_attention(
    query,
    key_cache,
    value_cache,
    page_table,
    cache_seqlens,
    softmax_scale,
    workspace,
    out=None,
    *,
    window=-1,
    parents=None,
):
    out = query.new_empty(query.shape, dtype=torch.bfloat16) if out is None else out
    _module().run(
        query,
        key_cache[:, 0],
        value_cache[:, 0],
        page_table,
        cache_seqlens,
        workspace.partial_output,
        workspace.partial_lse,
        out,
        window,
        softmax_scale,
        parents,
    )
    return out
