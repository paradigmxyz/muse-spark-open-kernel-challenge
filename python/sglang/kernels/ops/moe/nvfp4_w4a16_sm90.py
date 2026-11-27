import torch
from sglang.kernels.jit.utils import cache_once, load_jit
@cache_once
def _module():
    return load_jit("nvfp4_w4a16_sm90", cuda_files=["moe/nvfp4_w4a16_sm90.cuh"], cuda_wrappers=[("run_decode", "nvfp4_w4a16_sm90::decode::run"),
        ("run_prefill", "nvfp4_w4a16_sm90::prefill::run")])
def nvfp4_w4a16_sm90_moe_rows(x, topk_ids, w13, w2, rows, slot_rows, row_base=0):
    routes = topk_ids.numel()
    plan = torch.zeros(9 * w13[2].shape[0] + 68 + routes // 128, dtype=torch.int32, device=x.device)
    _module().run_prefill(x, topk_ids, w13[0], w13[1].view(torch.uint8), w2[0], w2[1].view(torch.uint8), w13[2], w2[2], plan,
        torch.empty(routes, dtype=torch.int64, device=x.device), rows,
        torch.empty(rows.shape[0], w13[1].shape[2] // 2, dtype=x.dtype, device=x.device), slot_rows.view(-1), row_base,
        getattr(w13[1], "lean_ms", None))
