"""Compile the batch-shaped variants of scheduling-path Triton kernels before the server reports ready.

Triton compiles a binary per specialization (constexprs, dtypes, integers equal to 1 / a multiple of 16 / neither), so
batch-following arguments compiled while serving. From each variant compiled so far we compile the allowed batch-shaped
values with mock arguments (no launch); a post-compile hook does the same until the server is ready.
"""

import ast
import itertools
import logging
import time

import torch

try:  # Triton 3.4+: knobs (the post-compile hook) and mock arguments
    import triton
    from triton import knobs
    from triton.runtime.jit import MockTensor
except ImportError:
    triton = None

logger = logging.getLogger(__name__)

INTEGER_CLASSES = (1, 16, 17)  # equal to 1, a multiple of 16, neither

_listed_kernels = {}  # JITFunction -> {batch-shaped argument: values}
_previous_hook = None


def _batch_shaped_arguments(max_running_requests: int) -> dict:
    """Kernel -> {batch-shaped argument: values it takes}. Not listed, as no argument follows the batch:
    write_req_to_token_pool_triton, _softcap_row_argmax_kernel, the DFlash prepare and accept kernels and
    set_kv_buffer_prefix_valid_tiled."""
    from sglang.kernels.ops.activation import softcap
    from sglang.kernels.ops.attention import muse_spark_qk_norm_rope_store as qk_norm, position
    from sglang.kernels.ops.memory import allocator, common, small_copy
    from sglang.kernels.ops.speculative import fused_kv_materialize
    from sglang.srt.mem_cache import allocation

    batch_buckets = sorted({triton.next_power_of_2(bs) for bs in range(1, max_running_requests + 1)})
    return {
        allocator.alloc_extend_kernel: {"bs_upper": batch_buckets},
        allocation.assign_req_to_token_pool: {"bs_upper": batch_buckets},
        common.get_last_loc_kernel: {"num_tokens": INTEGER_CLASSES},
        softcap._gathered_softcap_logits_kernel: {"num_tokens": INTEGER_CLASSES},
        fused_kv_materialize._fused_norm_rope_kernel_stacked: {"total_ctx": INTEGER_CLASSES},
        small_copy._small_copy_kernel: {"sizes": INTEGER_CLASSES, "cols": INTEGER_CLASSES},
        # n_rows = tokens x heads is never 1; BLOCK_M takes the buckets of qk_norm._triton_config
        qk_norm._qk_rms_norm_fwd_kernel: {"n_rows": INTEGER_CLASSES[1:], "BLOCK_M": (4, 8, 16, 32)},
        position.compute_position_kernel: {"has_prefix": (False, True)},
        allocator.get_and_clear_swa_pages_kernel: {
            "full_page_representatives": (MockTensor(torch.int32), MockTensor(torch.int64))
        },
    }


def _mock_argument(source, arg_type, path):
    """A value Triton specializes like argument ``path`` of the compiled kernel source (an ASTSource)."""
    if isinstance(arg_type, tuple):
        return tuple(_mock_argument(source, element_type, path + (i,)) for i, element_type in enumerate(arg_type))
    if path in source.constants:  # a constexpr, or an integer specialized as 1
        return source.constants[path]
    if arg_type.startswith("*"):
        return MockTensor(arg_type[1:])  # 16-byte aligned, like the pointers of all listed kernels
    if arg_type.startswith("fp"):
        return 1.0
    value = 16 if source.attrs.get(path) else 17
    return value + 2**32 if arg_type.endswith("64") else value  # keep the integer width


def _argument_combinations(names, base, batch_arguments):
    """Yield ``base`` with each combination of batch-shaped argument values. In a tuple argument (small_copy's
    per-field lengths), elements equal in ``base`` vary together."""
    scalars = [i for i, name in enumerate(names) if name in batch_arguments and not isinstance(base[i], tuple)]
    tuples = [i for i, name in enumerate(names) if name in batch_arguments and isinstance(base[i], tuple)]
    groups = sorted({element for i in tuples for element in base[i]})
    choices = [batch_arguments[names[i]] for i in scalars] + [INTEGER_CLASSES] * len(groups)
    for combination in itertools.product(*choices):
        arguments = list(base)
        for i, value in zip(scalars, combination):
            arguments[i] = value
        group_value = dict(zip(groups, combination[len(scalars) :]))
        for i in tuples:
            arguments[i] = tuple(group_value[element] for element in base[i])
        yield arguments


def _compile_batch_variants(kernel, batch_arguments: dict) -> None:
    """Compile the allowed batch-shaped values for every variant of ``kernel`` compiled so far."""
    for kernel_cache, key_cache, *_ in list(kernel.device_caches.values()):
        # A binary is found by its specialization and the launch options as passed: keep the variant's options.
        for (_, launch_options), cache_key in list(key_cache.items()):
            if cache_key not in kernel_cache:  # its compile failed
                continue
            source = kernel_cache[cache_key].src
            base = [_mock_argument(source, arg_type, (i,)) for i, arg_type in enumerate(source.signature.values())]
            for arguments in _argument_combinations(list(source.signature), base, batch_arguments):
                try:
                    kernel.warmup(*arguments, grid=(1,), **ast.literal_eval(launch_options))
                except Exception as error:  # a combination the kernel does not compile; never fail the caller
                    logger.debug("Triton prewarm skipped a %s variant: %s", kernel.fn.__name__, error)


def _expand_on_compile(*, fn, is_manual_warmup, **hook_arguments):
    if fn.jit_function in _listed_kernels and not is_manual_warmup:
        _compile_batch_variants(fn.jit_function, _listed_kernels[fn.jit_function])
    if _previous_hook is not None:
        _previous_hook(fn=fn, is_manual_warmup=is_manual_warmup, **hook_arguments)


def start_batch_variant_prewarm(max_running_requests: int) -> None:
    """Expand the variants compiled so far (graph capture) and, through the hook, those compiled next (warm-up)."""
    global _previous_hook
    if triton is None:
        return
    start = time.perf_counter()
    _listed_kernels.update(_batch_shaped_arguments(max_running_requests))
    for kernel, batch_arguments in _listed_kernels.items():
        _compile_batch_variants(kernel, batch_arguments)
    logger.info(f"Triton prewarm: batch-shaped variants compiled in {time.perf_counter() - start:.1f} s")
    _previous_hook = knobs.runtime.jit_post_compile_hook
    knobs.runtime.jit_post_compile_hook = _expand_on_compile


def stop_batch_variant_prewarm() -> None:
    """Remove the hook when the server is ready: serving never runs it."""
    if triton is not None and knobs.runtime.jit_post_compile_hook is _expand_on_compile:
        knobs.runtime.jit_post_compile_hook = _previous_hook
        logger.info("Triton prewarm: post-compile hook removed")



def prewarm_first_launches(scheduler) -> None:
    """Make the eager DFlash GEMMs' cuBLAS picks (a first one blocks the host ~100 ms; they change at m % 8 < 2)."""
    fc = scheduler.draft_worker.draft_model.fc
    w = scheduler.draft_worker._fused_kv_helper.flat_kv_weight_t
    n = min(scheduler.max_prefill_tokens, 16384)
    x = torch.empty((n, fc.weight.shape[1]), dtype=fc.weight.dtype, device=fc.weight.device)
    y = x.view(-1)[: n * w.shape[0]].view(n, -1)
    with torch.inference_mode():
        for m in range(1, n + 1):
            if m % 8 < 2:
                fc(x[:m])
                torch.mm(y[:m], w)
    del x, y
    torch.cuda.empty_cache()  # return the buffer
