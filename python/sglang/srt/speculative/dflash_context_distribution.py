"""Feature-sharded DFlash2 projection with the original full-width normalization.

Weights remain registered on their original model; the collective assembles output
features, not partial sums. Unsupported capabilities use the stock projection.
"""


class DFlashContextDistribution:
    def __init__(self, mode="feature-owned"):
        if mode not in ("baseline", "feature-owned"):
            raise ValueError(f"Unsupported context distribution mode: {mode!r}")
        self.mode = mode

    def __call__(self, model, target_hidden, tp_group):
        if self.mode == "baseline":
            return model.project_target_hidden(target_hidden)

        import torch
        import torch.nn.functional as F

        from sglang.srt.models.dflash import DFlash2DraftModel

        # This model's contract is replicated context -> linear -> full RMSNorm.
        # Other draft families may normalize before FC or use quantized linears.
        if type(model) is not DFlash2DraftModel or model.quantizable:
            return model.project_target_hidden(target_hidden)
        fc = model.fc
        world_size = int(tp_group.world_size)
        rank = int(tp_group.rank_in_group)
        if (
            type(fc) is not torch.nn.Linear
            or fc.bias is not None
            or fc.weight.dtype != torch.bfloat16
            or not fc.weight.is_cuda
            or not fc.weight.is_contiguous()
            or target_hidden.ndim != 2
            or target_hidden.shape[1] != fc.in_features
            or target_hidden.dtype != torch.bfloat16
            or target_hidden.device != fc.weight.device
            or world_size <= 1
            or not 0 <= rank < world_size
            or fc.out_features % world_size
        ):
            return model.project_target_hidden(target_hidden)
        if target_hidden.shape[0] == 0:
            return target_hidden.new_empty((0, fc.out_features))
        count = fc.out_features // world_size
        local = F.linear(target_hidden, fc.weight.narrow(0, rank * count, count))
        # Includes all-gather and its packing; normalization still sees full width.
        return model.hidden_norm(tp_group.all_gather(local, dim=1))
