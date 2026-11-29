"""Probe symmetric-memory collectives in a disposable CUDA context per rank."""

import subprocess
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

PROBE_TIMEOUT_SECONDS = 45
BARRIER_TIMEOUT_MS = 30_000


def probe(group, attempt, op="qkv"):
    """Run the local probe. The caller must vote even if it raises."""
    import torch
    import torch.distributed.distributed_c10d as c10d
    from sglang.srt.layers.muse_spark import sp_ag_pipeline

    available = (
        sp_ag_pipeline.O_PROJ_AVAILABLE if op == "o_proj" else sp_ag_pipeline.AVAILABLE
    )
    if not available:
        raise RuntimeError("Torch symmetric-memory APIs unavailable")
    store = c10d._get_process_group_store(group.cpu_group)
    key = f"muse-sp-ag-probe-{attempt}"
    # The FileStore path must be visible to every rank on the host.
    if group.rank_in_group == 0:
        directory = tempfile.mkdtemp(prefix="muse-sp-ag-probe-")
        store.set(key, str(Path(directory) / "rendezvous"))
    store.wait([key], timedelta(seconds=PROBE_TIMEOUT_SECONDS))
    rendezvous = store.get(key).decode()
    # A subprocess timeout also tears down kernels stuck in device barriers.
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                rendezvous,
                str(group.rank_in_group),
                str(group.world_size),
                str(torch.cuda.current_device()),
                op,
            ],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SECONDS,
        )
        if result.returncode:
            raise RuntimeError(
                f"probe exit={result.returncode}: {result.stderr[-2000:]}"
            )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"SP {op} functional probe exceeded {PROBE_TIMEOUT_SECONDS}s"
        ) from exc
    # Leave the rendezvous file for peers that are still probing.


def _run(rendezvous, rank, world, device, op):
    import torch
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo",
        init_method="file://" + rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=30),
    )
    group = dist.group.WORLD
    if op == "o_proj":
        _probe_o_proj(torch, group, rank, world, device)
    else:
        _probe_qkv(torch, symm_mem, group, rank, world, device)
    dist.destroy_process_group()


def _probe_qkv(torch, symm_mem, group, rank, world, device):
    local = symm_mem.empty((1, 8), dtype=torch.bfloat16, device=f"cuda:{device}")
    handle = symm_mem.rendezvous(local, group=group.group_name)
    local.fill_(rank + 1)
    handle.barrier(channel=0, timeout_ms=BARRIER_TIMEOUT_MS)
    weight = torch.ones((8, 8), dtype=local.dtype, device=local.device)
    gathered, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
        local,
        [weight],
        gather_dim=0,
        group_name=group.group_name,
        return_A=True,
    )
    handle.barrier(channel=1, timeout_ms=BARRIER_TIMEOUT_MS)
    torch.cuda.synchronize()
    expected = torch.arange(1, world + 1, device=local.device).to(local.dtype)[:, None]
    if not torch.equal(gathered, expected.expand(world, 8)):
        raise RuntimeError("SP AG probe gather value mismatch")
    if not torch.equal(outputs[0], (expected * 8).expand(world, 8)):
        raise RuntimeError("SP AG probe fused GEMM value mismatch")


def _probe_o_proj(torch, group, rank, world, device):
    # Distinct rows check scatter order. The sums are exact in BF16 at TP8.
    x = torch.arange(world, device=f"cuda:{device}", dtype=torch.bfloat16)
    x = (x + rank).unsqueeze(1).expand(world, 8).contiguous()
    weight = torch.ones((8, 8), dtype=x.dtype, device=x.device)
    output = torch.ops.symm_mem.fused_matmul_reduce_scatter(
        x, weight.t(), "sum", scatter_dim=0, group_name=group.group_name
    )
    expected = 8 * (world * rank + world * (world - 1) // 2)
    torch.cuda.synchronize()
    if output.shape != (1, 8) or not torch.equal(
        output, torch.full_like(output, expected)
    ):
        raise RuntimeError("SP O-projection probe fused reduce-scatter value mismatch")


if __name__ == "__main__":
    _run(sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5])
