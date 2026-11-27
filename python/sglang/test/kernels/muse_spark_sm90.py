"""Shared fixtures for the Muse Spark SM90 kernel tests in ``sglang/test/muse_spark/``:
capability skips, a multi-GPU launcher, seeded NVFP4 experts and FP64 references."""

import functools
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def requires_sm90(gpus: int = 1):
    """Skip unless ``gpus`` SM90 GPUs are visible (the kernels' gate; others run stock)."""
    ok = torch.cuda.is_available() and torch.cuda.device_count() >= gpus
    ok = ok and torch.cuda.get_device_capability() == (9, 0)
    return pytest.mark.skipif(not ok, reason=f"needs {gpus} SM90 GPU(s)")


def rel_l2(x: torch.Tensor, ref: torch.Tensor) -> float:
    """Relative L2 error of ``x`` against ``ref``, computed in FP64."""
    x, ref = x.double(), ref.double()
    return ((x - ref).norm() / ref.norm()).item()


def run_on_ranks(check, *args, world_size: int = 2):
    from sglang.srt.utils.network import get_free_port

    port = get_free_port()
    mp.spawn(_rank_main, (world_size, port, check, args), nprocs=world_size)


def _rank_main(rank, world_size, port, check, args):
    import sglang.srt.distributed.parallel_state as ps

    torch.cuda.set_device(rank)
    url = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("cpu:gloo,cuda:nccl", url, rank=rank, world_size=world_size)
    group = ps.init_world_group(list(range(world_size)), rank, "nccl")
    ps.get_parallel().override_permanently(world_group=group)
    with mock.patch.object(ps, "get_moe_ep_group", return_value=group):
        check(group, *args)
    dist.destroy_process_group()


def all_gather(x, group):
    out = x.new_empty(group.world_size, *x.shape)
    dist.all_gather_into_tensor(out, x.contiguous(), group=group.device_group)
    return out


def expert_map(num_experts: int, local: list) -> torch.Tensor:
    ids = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda")
    ids[local] = torch.arange(len(local), dtype=torch.int32, device="cuda")
    return ids


def skewed_topk(num_tokens: int, num_experts: int, top_k: int = 8) -> torch.Tensor:
    weights = 0.7 ** torch.arange(num_experts).expand(num_tokens, -1)
    g = torch.Generator().manual_seed(num_tokens)
    return torch.multinomial(weights, top_k, generator=g).int().cuda()


@functools.cache
def nvfp4_experts(expert_ids: tuple, slots: int = 0) -> tuple[dict, list]:
    """Deterministic per-expert NVFP4 bytes and FP32 W13/W2 reference without global
    scales. E4M3 scales include negatives, zeros and subnormals; slots reserve replicas."""
    from sglang.kernels.ops.moe.nvfp4_w4a16_cute import (
        K_DIM,
        N_DIM,
        NCB,
        NCHUNK,
        repack,
    )
    from sglang.test.quant_ref_utils import break_fp4_bytes

    params, weights, units = {}, [], len(expert_ids) * NCB * NCHUNK
    for i, (name, rows) in enumerate((("w13", 2 * N_DIM), ("w2", K_DIM))):
        codes, scales = [], []
        for e in expert_ids + expert_ids[:1] * slots:
            kw = dict(generator=torch.Generator("cuda").manual_seed(2 * e + i))
            codes.append(torch.randint(256, (rows, K_DIM // 2), device="cuda", **kw))
            scale = torch.randn((rows, K_DIM // 16), device="cuda", **kw)
            scales.append(scale.to(torch.float8_e4m3fn))
        codes, scales = torch.stack(codes).byte(), torch.stack(scales)
        # E2M1 codes (low nibble first) x E4M3 scale per 16 (stock's reference decode).
        w = break_fp4_bytes(codes[: len(expert_ids)].flatten(0, 1)).view(
            -1, rows, K_DIM
        )
        weights.append(w * scales[: len(expert_ids)].float().repeat_interleave(16, -1))
        codes, scales = repack(codes, scales)
        params[f"{name}_sm90_codes"] = codes[:units]
        params[f"{name}_sm90_scales"] = scales[:units]
        gs = [1 / (64 + 32 * i + e) for e in expert_ids]
        params[f"{name}_sm90_global_scale"] = torch.tensor(gs, device="cuda")
    return params, weights


def moe_reference(x, topk_ids, w13, w2, scales=(None, None), bf16_at=()):
    """FP64 scaled W13/SiLU/W2 reference; invalid routes are zero. bf16_at reproduces
    the tested kernel's BF16 intermediate stores and rounding."""

    def bf16(name, t):
        return t.bfloat16().double() if name in bf16_at else t

    ref = torch.zeros(
        *topk_ids.shape, w2.shape[1], dtype=torch.float64, device=x.device
    )
    for e in range(len(w13)):
        t, k = (topk_ids == e).nonzero(as_tuple=True)
        gate_up = x[t].double() @ w13[e].double().T
        if scales[0] is not None:
            gate_up *= scales[0][e].item()
        gate, up = bf16("gate_up", gate_up).chunk(2, 1)
        h = bf16("h", gate * torch.sigmoid(gate) * up)
        ref[t, k] = (
            h @ w2[e].double().T * (1 if scales[1] is None else scales[1][e].item())
        )
    return ref
