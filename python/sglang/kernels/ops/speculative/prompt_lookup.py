from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    import torch
    from tvm_ffi.module import Module


@cache_once
def _jit_prompt_lookup_module(block_size: int) -> Module:
    args = make_cpp_args(block_size)
    return load_jit(
        "speculative_prompt_lookup",
        *args,
        cuda_files=["speculative/prompt_lookup.cuh"],
        cuda_wrappers=[("prompt_lookup_draft", f"prompt_lookup_draft<{args}>")],
    )


def build_prompt_lookup_draft(block_size: int) -> None:
    """Compile the kernel for `block_size` now instead of on its first call."""
    _jit_prompt_lookup_module(block_size)


@debug_kernel_api
def prompt_lookup_draft(
    draft_tokens: torch.Tensor,
    proposals: torch.Tensor,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    history: torch.Tensor,
    min_match: int,
) -> None:
    """Swap each row's drafts for its prompt-lookup block where the block lines up.

    All int64 on one CUDA device, B = draft_tokens.shape[1]: draft_tokens [bs, B]
    (bonus token first, drafts updated in place), proposals [bs, 2 * B + 1]
    (continuation, base, match length; see prompt_lookup.cuh), req_pool_indices
    and prefix_lens [bs], history [request slots, 2 * B] (zero-initialized,
    owned by the caller across steps).
    """
    _jit_prompt_lookup_module(draft_tokens.shape[1]).prompt_lookup_draft(
        draft_tokens, proposals, req_pool_indices, prefix_lens, history, min_match
    )
