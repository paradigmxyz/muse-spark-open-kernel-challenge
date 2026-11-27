"""Overlapped sequence-parallel collectives using PyTorch symmetric memory."""

import torch

try:
    import torch.distributed._symmetric_memory as symm_mem

    _HAS_SYMM_MEM = all(
        hasattr(symm_mem, name)
        for name in (
            "get_symm_mem_workspace",
            "_get_backend_stream",
            "empty",
            "rendezvous",
        )
    )
except ImportError:
    _HAS_SYMM_MEM = False

AVAILABLE = _HAS_SYMM_MEM and hasattr(torch.ops.symm_mem, "fused_all_gather_matmul")
O_PROJ_AVAILABLE = _HAS_SYMM_MEM and hasattr(
    torch.ops.symm_mem, "fused_matmul_reduce_scatter"
)

_qkv_workspaces = set()
_o_proj_workspaces = set()
_moe_workspaces = {}
_copy_streams = {}


def _backend_stream(device):
    # Use the CUDA wrapper so breakable graph capture tracks its waits.
    if device not in _copy_streams:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up SP copy stream before capture")
        base = symm_mem._get_backend_stream()
        _copy_streams[device] = torch.cuda.Stream(
            stream_id=base.stream_id,
            device_index=base.device_index,
            device_type=base.device_type,
        )
    return _copy_streams[device]


def qkv_eligible(linear):
    """Check whether the fused QKV path supports this projection."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return (
        AVAILABLE
        and linear.bias is None
        and isinstance(linear.quant_method, UnquantizedLinearMethod)
        and linear.weight.dtype in (torch.bfloat16, torch.float16)
    )


def qkv(linear, local, num_tokens, group):
    """Gather token shards and project QKV."""
    from sglang.srt.runtime_context import max_prefill_buffer_tokens

    key = (group.group_name, local.device, local.dtype, local.shape[1])
    if key not in _qkv_workspaces:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up SP QKV pipeline before prefill capture")
        # Captured graphs retain peer mappings, so reserve the ceiling in warmup.
        rows = -(-max(num_tokens, max_prefill_buffer_tokens()) // group.size())
        symm_mem.get_symm_mem_workspace(
            group.group_name, rows * local.shape[1] * local.element_size()
        )
        _backend_stream(local.device)
        _qkv_workspaces.add(key)
    # Request the gathered input to keep the local-first schedule.
    # Explicit waits let breakable capture track the backend stream.
    main, copy = torch.cuda.current_stream(), _backend_stream(local.device)
    copy.wait_stream(main)
    _, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
        local.contiguous(),
        [linear.weight.t()],
        gather_dim=0,
        group_name=group.group_name,
        return_A=True,
    )
    main.wait_stream(copy)
    return outputs[0][:num_tokens]


def o_proj_eligible(linear, x):
    """Check whether the fused reduce-scatter supports this projection."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return (
        O_PROJ_AVAILABLE
        and linear.bias is None
        and isinstance(linear.quant_method, UnquantizedLinearMethod)
        and x.ndim == 2
        and x.dtype == linear.weight.dtype == torch.bfloat16
    )


def o_proj(linear, x, group):
    """Project rank-local attention heads and reduce-scatter BF16 token rows."""
    from sglang.srt.runtime_context import max_prefill_buffer_tokens

    key = (group.group_name, x.device, x.dtype, linear.weight.shape[0])
    if key not in _o_proj_workspaces:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Warm up SP O-projection pipeline before prefill capture"
            )
        # AsyncTP alternates between two peer buffers of one output shard each.
        rows = -(-max(x.shape[0], max_prefill_buffer_tokens()) // group.size())
        symm_mem.get_symm_mem_workspace(
            group.group_name, 2 * rows * linear.weight.shape[0] * x.element_size()
        )
        _backend_stream(x.device)
        _o_proj_workspaces.add(key)
    # Track the backend stream across the fused op during breakable capture.
    main, copy = torch.cuda.current_stream(), _backend_stream(x.device)
    copy.wait_stream(main)
    output = torch.ops.symm_mem.fused_matmul_reduce_scatter(
        x.contiguous(),
        linear.weight.t(),
        "sum",
        scatter_dim=0,
        group_name=group.group_name,
    )
    main.wait_stream(copy)
    return output


def start_moe_gather(local, group):
    """Start gathering expert inputs on the backend stream."""
    from sglang.srt.layers.muse_spark.sp_moe_gather import MoeGather

    group_name = group.device_group.group_name
    key = (group_name, local.device, local.dtype, local.shape)
    if key not in _moe_workspaces:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up SP MoE pipeline before prefill capture")
        _moe_workspaces[key] = MoeGather(
            local,
            symm_mem,
            _backend_stream(local.device),
            group_name,
            group.rank_in_group,
            group.world_size,
        )
    return _moe_workspaces[key].start(local)
