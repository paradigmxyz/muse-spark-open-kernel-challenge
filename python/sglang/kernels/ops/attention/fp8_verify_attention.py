import torch

from sglang.kernels.jit.utils import cache_once, load_jit

Q_LEN, NUM_KV_HEADS, GROUP, HEAD_DIM, MAX_BATCH = 8, 2, 8, 64, 32
_SLOT_BYTES = (Q_LEN * GROUP * HEAD_DIM + 2 * Q_LEN * GROUP) * 4


def supports(*shape: int) -> bool:
    return shape == (Q_LEN, NUM_KV_HEADS * GROUP, NUM_KV_HEADS, HEAD_DIM)


@cache_once
def num_splits(device_index: int) -> int:
    return 2 * torch.cuda.get_device_properties(device_index).multi_processor_count


def workspace_bytes(device_index: int) -> int:
    return (num_splits(device_index) + MAX_BATCH) * NUM_KV_HEADS * _SLOT_BYTES


@cache_once
def load_module():
    return load_jit(
        "fp8_verify_attention",
        cuda_files=["attention/fp8_verify_attention.cuh"],
        cuda_wrappers=[("fp8_verify_attention", "fp8_verify_attention")],
        extra_dependencies=["cutlass"],
    )


def fp8_verify_attention(q, *args):
    n, batch, ws = num_splits(q.device.index), args[2].shape[0], args[7]
    assert q.shape[0] == Q_LEN * batch, "fp8_verify_attention: num_tokens != 8 * batch"
    assert -1 <= args[10] < 1 << 30, "fp8_verify_attention: window_left"
    assert 1 <= n <= 65535, f"fp8_verify_attention: num_splits {n}"
    assert ws.numel() * ws.element_size() >= (n + batch) * NUM_KV_HEADS * _SLOT_BYTES, (
        "fp8_verify_attention: workspace too small"
    )
    load_module().fp8_verify_attention(q, *args, n)
    return args[6]
