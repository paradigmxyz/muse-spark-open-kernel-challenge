# okc serving piece 2: the routed experts on one weight layout for every token count (SGLANG_OKC_MOE).
# The expert GEMMs are sgl-project/sglang#50800's grouped NVFP4 W4A16 Hopper op (ericligit05, Apache-2.0; ported as
# kernels/ops/moe/nvfp4_w4a16_sm90.py with its repack and JIT check). Its per-route output feeds stock's own
# post-expert norm and weighted sum (muse_spark_post_expert_finalize_triton), so the finalize is stock's.
# The SGLang glue in this file is ours (Prasanna Gautam, team prasincs), Apache-2.0.
import logging

import torch

from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum
from sglang.kernels.ops.moe.nvfp4_w4a16_sm90 import _module, nvfp4_w4a16_sm90_moe
from sglang.kernels.ops.quantization.nvfp4_sm90_repack import Nvfp4Sm90Experts, repack_modelopt_nvfp4_moe_for_sm90

_LOG = logging.getLogger(__name__)
_STATS = {"on": 0, "off": 0}
HD = 4096       # MuseSpark1x: hidden = expert intermediate = 4096
_WARMED = set()


def _drop(layer, name):
    if name in layer._parameters:
        del layer._parameters[name]
    elif hasattr(layer, name):
        delattr(layer, name)


@torch.no_grad()
def prepare_layer(layer) -> bool:
    """Repack one layer's local experts into the op's layout in place of the checkpoint tensors. False keeps stock's
    path (the caller then runs Marlin's preparation as usual)."""
    w13, w2 = layer.gate_up_proj.data, layer.down_proj.data
    sf13, sf2 = layer.gate_up_proj_weight_scale.data, layer.down_proj_weight_scale.data
    gs13, gs2 = layer.gate_up_proj_weight_scale_2.data, layer.down_proj_weight_scale_2.data
    E = w13.shape[0]
    shapes_ok = (torch.cuda.get_device_capability(w13.device) == (9, 0)
                 and w13.shape == (E, 2 * HD, HD // 2) and w2.shape == (E, HD, HD // 2)
                 and sf13.shape == (E, 2 * HD, HD // 16) and sf2.shape == (E, HD, HD // 16)
                 and sf13.dtype == torch.float8_e4m3fn and sf2.dtype == torch.float8_e4m3fn
                 and layer.moe_runner_config.is_gated and not getattr(layer, "inference_moe_w13_interleaved", False))
    if not shapes_ok:
        _STATS["off"] += 1
        _LOG.warning("okc_moe: layer keeps stock's Marlin path (shapes or device not the op's); %s", _STATS)
        return False
    dev = w13.device
    _module()   # compile (or load) the op now, outside any CUDA-graph capture
    # Marlin carries one global scale per expert for gate and up: stock keeps the gate's column (modelopt_quant.py)
    # and rounds both scales to bf16 (prepare_moe_nvfp4_layer_for_marlin). Pass the same values, so each expert's
    # output scale is stock's, not the more exact fp32 one.
    gsA = (gs13[:, 0] if gs13.dim() == 2 else gs13.reshape(E)).to(torch.bfloat16).float().contiguous()
    gsB = gs2.reshape(E).to(torch.bfloat16).float().contiguous()
    # Allocate the outputs before any repack temporary exists, so each gets a block of its own size: carved from a
    # larger freed temporary, it pins the rest of that block (+13.1 GB/GPU over 60 layers in judged run ee5deb9e).
    torch.cuda.empty_cache()
    out = Nvfp4Sm90Experts(
        w13=torch.empty((E, 2 * HD // 256, HD // 64, 16, 576), dtype=torch.uint8, device=dev),
        w2=torch.empty((E, HD // 256, HD // 64, 16, 576), dtype=torch.uint8, device=dev),
        gs13=torch.empty(E, dtype=torch.float32, device=dev),
        gs2=torch.empty(E, dtype=torch.float32, device=dev),
        hidden=HD,
        intermediate=HD,
    )
    layer._okc_moe = repack_modelopt_nvfp4_moe_for_sm90(w13, sf13, gsA, w2, sf2, gsB, out=out)
    for name in ("gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale",
                 "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2"):
        _drop(layer, name)
    # Return the freed checkpoint and temporary blocks to the driver, so the next layer's outputs get fresh blocks.
    torch.cuda.empty_cache()
    _warm(layer._okc_moe, dev)
    _STATS["on"] += 1
    if _STATS["on"] == 1 or _STATS["on"] % 10 == 0:
        _LOG.info("okc_moe: layers on the grouped NVFP4 op %s", _STATS)
    return True


@torch.no_grad()
def _warm(experts, dev):
    """Launch the op once per device at a decode and a prefill size, synchronously, while no collective is in flight.
    CUDA loads modules lazily at a kernel's first launch; a first launch during warm-up or graph capture can wait
    behind this rank's own spinning NCCL kernel while its peers wait in theirs (cf. sgl-project/sglang#33642): seen
    as a TP8/EP8 startup hang (IMJ-225). The cache is emptied around each size so no workspace pins a freed block."""
    if dev in _WARMED:
        return
    g = torch.Generator(device=dev).manual_seed(0)
    E = experts.gs13.shape[0]
    for m in (8, 16384):
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        x = torch.zeros((m, HD), dtype=torch.bfloat16, device=dev)
        ids = torch.randint(0, E, (m, 8), generator=g, device=dev, dtype=torch.int32)
        nvfp4_w4a16_sm90_moe(x, ids, experts)
        del x, ids
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    _WARMED.add(dev)


def forward(experts, hidden_states, topk_scores, topk_ids, post_expert_norm):
    """Routed experts, then stock's post-expert norm and weighted sum, for any token count."""
    from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts

    M = hidden_states.shape[0]
    if M == 0:
        return torch.empty((0, HD), dtype=torch.bfloat16, device=hidden_states.device)
    x = hidden_states.contiguous()
    if x.data_ptr() & 15:   # the op loads x 16 B at a time
        x = x.clone()
    ids = topk_ids.to(torch.int32)
    if experts._expert_map is not None:   # global -> local ids, -1 for other ranks' experts (stock's mapping)
        ids = _map_topk_ids_to_local_experts(ids, experts._expert_map)
    ids = ids.contiguous()
    y = nvfp4_w4a16_sm90_moe(x, ids, experts._okc_moe)   # [M * top_k, H], zeros for non-local routes
    if experts._post_expert_norm is not post_expert_norm:
        experts.set_post_expert_norm(post_expert_norm)
    if experts._post_expert_norm_weight is None:
        raise RuntimeError("okc_moe: post-expert norm without a fused weight; run without SGLANG_OKC_MOE")
    return fused_post_expert_norm_weighted_sum(
        y.view(M, ids.shape[1], HD),
        topk_scores,
        norm_weight=experts._post_expert_norm_weight,
        eps=experts._post_expert_norm_eps,
        weight_first=experts._post_expert_norm_weight_first,
        slot_expert_ids=ids,
    )
