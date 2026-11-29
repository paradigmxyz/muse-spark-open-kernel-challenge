import torch


def uniform_adoption(local_ok: bool) -> bool:
    """Return whether every TP rank accepts the startup feature."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return local_ok
    from sglang.srt.distributed import get_tp_group

    vote = torch.tensor([int(local_ok)], dtype=torch.int32, device="cpu")
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=get_tp_group().cpu_group)
    return bool(vote.item())
